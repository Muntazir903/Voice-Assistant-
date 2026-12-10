import logging
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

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
DEFAULT_DURATION = 10.0
AUDIO_DTYPE = "int16"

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

    def record_audio(
        self,
        duration: float = DEFAULT_DURATION,
    ) -> Path:
        """Record audio from the default microphone and save it as WAV."""

        if duration <= 0:
            raise ValueError("Recording duration must be greater than zero.")

        RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        audio_path = RECORDINGS_DIR / f"recording_{timestamp}.wav"

        logger.info("Recording started. Duration: %.1f seconds", duration)

        try:
            audio = sd.rec(
                int(duration * SAMPLE_RATE),
                samplerate=SAMPLE_RATE,
                channels=CHANNELS,
                dtype=AUDIO_DTYPE,
            )
            sd.wait()

            write(
                str(audio_path),
                SAMPLE_RATE,
                audio,
            )

        except (sd.PortAudioError, OSError) as error:
            logger.exception("Microphone recording failed.")
            raise RuntimeError(f"Unable to record audio: {error}") from error

        logger.info("Recording saved: %s", audio_path.name)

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
