from datetime import datetime
from pathlib import Path

import sounddevice as sd
from scipy.io.wavfile import read as read_wav
from supertonic import TTS

import utility
import models

# Audio configuration
SAMPLE_RATE = 44100
OUTPUT_DIR = utility.BASE_DIR / "recordings" / "tts"

logger = utility.log_config("tts.log")


class SpeechSynthesizer:
    """Generate and play speech using local Supertonic TTS."""

    def __init__(self):
        self.model = None
        self.voice_style = None

        self.voice_name = models.TTS_VOICE
        self.speed = models.TTS_SPEED
        self.total_steps = models.TTS_STEPS

        self._validate_configuration()
        self._initialize_model()

    def _validate_configuration(self) -> None:
        """Validate TTS configuration before loading the model."""

        if not 0.7 <= self.speed <= 2.0:
            raise ValueError("TTS_SPEED must be between 0.7 and 2.0.")

        if not 5 <= self.total_steps <= 12:
            raise ValueError("TTS_STEPS must be between 5 and 12.")

        if self.voice_name not in {
            "M1",
            "M2",
            "M3",
            "M4",
            "M5",
            "F1",
            "F2",
            "F3",
            "F4",
            "F5",
        }:
            raise ValueError(f"Unsupported TTS voice: {self.voice_name}")

    def _initialize_model(self) -> None:
        """Load Supertonic and its selected voice style."""

        try:
            logger.info("Initializing Supertonic TTS model...")

            self.model = TTS(auto_download=True)

            self.voice_style = self.model.get_voice_style(voice_name=self.voice_name)

            logger.info(
                "Supertonic initialized successfully. Voice: %s",
                self.voice_name,
            )

        except Exception as error:
            logger.exception("Failed to initialize Supertonic.")
            raise RuntimeError(
                "Could not initialize Supertonic TTS. "
                "Check your installation and model download."
            ) from error

    def generate_speech(
        self,
        text: str,
        language: str | None = None,
    ) -> tuple[Path, float]:
        """Convert text into speech and save it as a WAV file."""

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Text cannot be empty.")

        if self.model is None or self.voice_style is None:
            raise RuntimeError("TTS model has not been initialized.")

        language_code = models.resolve_language(language)

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        audio_path = OUTPUT_DIR / f"speech_{timestamp}.wav"

        try:
            logger.info(
                "Generating speech | Language: %s | Voice: %s",
                language_code,
                self.voice_name,
            )

            wav, duration = self.model.synthesize(
                text=text.strip(),
                voice_style=self.voice_style,
                lang=language_code,
                total_steps=self.total_steps,
                speed=self.speed,
            )

            self.model.save_audio(
                wav,
                str(audio_path),
            )

            audio_duration = float(duration[0])

            logger.info(
                "Speech generated | Duration: %.2f seconds | File: %s",
                audio_duration,
                audio_path.name,
            )

            return audio_path, audio_duration

        except Exception as error:
            logger.exception("Speech generation failed.")
            raise RuntimeError("Failed to generate speech using Supertonic.") from error

    @staticmethod
    def play_audio(audio_path: Path) -> None:
        """Play a generated WAV file through the default audio device."""

        audio_path = Path(audio_path)

        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        try:
            sample_rate, audio = read_wav(str(audio_path))

            sd.play(
                audio,
                samplerate=sample_rate,
            )

            sd.wait()

        except (sd.PortAudioError, OSError) as error:
            logger.exception("Audio playback failed.")
            raise RuntimeError(f"Could not play audio: {error}") from error

    def speak(
        self,
        text: str,
        language: str | None = None,
    ) -> Path:
        """Generate speech and immediately play it."""

        audio_path, duration = self.generate_speech(
            text=text,
            language=language,
        )

        print(f"Speaking... ({duration:.2f} seconds)")

        self.play_audio(audio_path)

        return audio_path
