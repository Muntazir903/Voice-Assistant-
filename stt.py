import time
from collections import deque
from math import ceil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from silero_vad import load_silero_vad
import numpy as np
import torch

import sounddevice as sd
from scipy.io.wavfile import write
from groq import (
    Groq,
    APIConnectionError,
    APIStatusError,
    RateLimitError,
)

import utility
import models

# Audio configuration
SAMPLE_RATE = 16000
CHANNELS = 1
DEFAULT_DURATION = 5.0
AUDIO_DTYPE = "int16"

# Silero VAD configuration
FRAME_SIZE = 512
FRAME_DURATION = FRAME_SIZE / SAMPLE_RATE

SPEECH_THRESHOLD = 0.5
SILENCE_THRESHOLD = 0.35

SILENCE_DURATION = 3.0
START_TIMEOUT = 10.0
MAX_RECORDING_DURATION = 30.0
PRE_ROLL_DURATION = 0.3


RECORDINGS_DIR = utility.BASE_DIR / "recordings"

logger = utility.log_config("stt.log")


@dataclass(frozen=True)
class TranscriptionResult:
    """Store the result and metadata of an audio transcription."""

    text: str
    language: str
    latency: float


class SpeechRecognizer:
    """Record microphone audio and transcribe it using Groq Whisper."""

    def __init__(self, client: Groq):
        self.client = client
        self.model = models.GROQ_STT_MODEL
        
        logger.info("Loading Silero VAD model")
        
        try: 
            self.vad_model = load_silero_vad()
        except Exception as e:
            logger.error("Failed to load Silero VAD model: %s", e)
            raise
        
        logger.info("Silero VAD initialized successfully")    
        
    def record_audio(
        self,
        max_duration: float = MAX_RECORDING_DURATION,
        silence_duration: float = SILENCE_DURATION,
        start_timeout: float = START_TIMEOUT,    ) -> Path:
        """Record audio from the default microphone and save it as WAV."""

        
        if max_duration <= 0:
            raise ValueError("Maximum recording duration must be positive.")

        if silence_duration <= 0 or start_timeout <= 0:
            raise ValueError("Timeout values must be positive.")

        RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)

        pre_roll_frames = max(
            1,
            ceil(PRE_ROLL_DURATION / FRAME_DURATION),
        )

        silence_frames_required = max(
            1,
            ceil(silence_duration / FRAME_DURATION),
        )

        max_frames = ceil(
            max_duration * SAMPLE_RATE / FRAME_SIZE
        )

        pre_roll = deque(maxlen=pre_roll_frames)
        recorded_frames = []

        speech_started = False
        silence_frames = 0
        total_recorded_frames = 0

        start_time = time.monotonic()

        self.vad_model.reset_states()

        logger.info("Listening for speech...")

        try:
            with sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=CHANNELS,
                dtype=AUDIO_DTYPE,
                blocksize=FRAME_SIZE,
            ) as stream:

                while True:
                    audio_chunk, overflowed = stream.read(FRAME_SIZE)

                    if overflowed:
                        logger.warning("Audio input overflow detected.")

                    audio_float = (
                        audio_chunk[:, 0].astype(np.float32) / 32768.0
                    )

                    audio_tensor = torch.from_numpy(audio_float)

                    speech_probability = self.vad_model(
                        audio_tensor,
                        SAMPLE_RATE,
                    ).item()

                    if not speech_started:
                        pre_roll.append(audio_chunk.copy())

                        if speech_probability >= SPEECH_THRESHOLD:
                            speech_started = True
                            recorded_frames.extend(pre_roll)

                            total_recorded_frames = len(recorded_frames)

                            print("Speech detected. Recording...")

                            logger.info(
                                "Speech detected. Probability: %.3f",
                                speech_probability,
                            )

                        elif time.monotonic() - start_time >= start_timeout:
                            raise RuntimeError(
                                "No speech detected. Please try again."
                            )

                        continue

                    # Speech has started: preserve subsequent audio.
                    recorded_frames.append(audio_chunk.copy())
                    total_recorded_frames += 1

                    if speech_probability < SILENCE_THRESHOLD:
                        silence_frames += 1
                    else:
                        silence_frames = 0

                    if silence_frames >= silence_frames_required:
                        logger.info(
                            "Speech ended after %.2f seconds of silence.",
                            silence_duration,
                        )
                        break

                    if total_recorded_frames >= max_frames:
                        logger.warning(
                            "Maximum recording duration reached."
                        )
                        break

        except sd.PortAudioError as error:
            logger.exception("Microphone recording failed.")
            raise RuntimeError(
                f"Unable to record audio: {error}"
            ) from error

        finally:
            self.vad_model.reset_states()

        if not recorded_frames:
            raise RuntimeError("No audio was recorded.")

        # Combine frames into a single WAV-compatible array.
        audio = np.concatenate(recorded_frames, axis=0)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        audio_path = RECORDINGS_DIR / f"recording_{timestamp}.wav"

        write(
            str(audio_path),
            SAMPLE_RATE,
            audio,
        )

        duration = len(audio) / SAMPLE_RATE

        logger.info(
            "Recording saved: %s | Duration: %.2f seconds",
            audio_path.name,
            duration,
        )

        print(f"Recording completed: {duration:.2f} seconds")

        return audio_path

    def transcribe(self, audio_path: Path) -> TranscriptionResult:
        """Transcribe an audio file and retrieve its detected language."""

        audio_path = Path(audio_path).expanduser().resolve()

        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        if not audio_path.is_file():
            raise ValueError("The supplied audio path is not a file.")

        if audio_path.stat().st_size == 0:
            raise ValueError("The audio file is empty.")

        logger.info(
            "Sending audio to Groq Whisper. Model: %s",
            self.model,
        )

        start_time = time.perf_counter()

        try:
            with audio_path.open("rb") as audio_file:

                request_params = {
                    "file": audio_file,
                    "model": self.model,
                    "response_format": "verbose_json",
                    "temperature": 0.0,
                }

                # Allow Whisper to detect the language automatically.
                if models.STT_LANGUAGE != "auto":
                    request_params["language"] = models.STT_LANGUAGE

                response = self.client.audio.transcriptions.create(**request_params)

            latency = time.perf_counter() - start_time

            text = (response.text or "").strip()
            language = getattr(response, "language", None) or "unknown"

            result = TranscriptionResult(
                text=text,
                language=language,
                latency=latency,
            )

            logger.info(
                "Transcription completed | Language: %s | Latency: %.3f seconds",
                result.language,
                result.latency,
            )

            if not result.text:
                logger.warning("No speech detected in the audio.")

            return result

        except RateLimitError as error:
            logger.error("Groq rate limit exceeded.")
            raise RuntimeError(
                "Groq rate limit exceeded. Please try again later."
            ) from error

        except APIConnectionError as error:
            logger.error("Unable to connect to Groq.")
            raise RuntimeError(
                "Could not connect to Groq. Check your internet connection."
            ) from error

        except APIStatusError as error:
            logger.error(
                "Groq API returned HTTP %s.",
                error.status_code,
            )
            raise RuntimeError(
                f"Groq API returned HTTP {error.status_code}."
            ) from error

    