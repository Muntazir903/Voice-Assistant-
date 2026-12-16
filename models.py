"""Model and language configurations for the voice assistant."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Configuration
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Groq Model Configurations
GROQ_STT_MODEL = os.getenv(
    "GROQ_STT_MODEL",
    "whisper-large-v3-turbo",
)

GROQ_LLM_MODEL = os.getenv(
    "GROQ_LLM_MODEL",
    "openai/gpt-oss-120b",
)

# STT Language Configuration
STT_LANGUAGE = os.getenv("STT_LANGUAGE", "auto")

# TTS Configuration
TTS_VOICE = os.getenv("TTS_VOICE", "M1")
TTS_SPEED = float(os.getenv("TTS_SPEED", "1.0"))
TTS_STEPS = int(os.getenv("TTS_STEPS", "5"))

# VAD Configuration
VAD_FRAME_SIZE = int(os.getenv("VAD_FRAME_SIZE", "512"))
VAD_SPEECH_THRESHOLD = float(os.getenv("VAD_SPEECH_THRESHOLD", "0.5"))
VAD_SILENCE_THRESHOLD = float(os.getenv("VAD_SILENCE_THRESHOLD", "0.35"))
VAD_SILENCE_DURATION = float(os.getenv("VAD_SILENCE_DURATION", "3.0"))
VAD_START_TIMEOUT = float(os.getenv("VAD_START_TIMEOUT", "10.0"))
VAD_MAX_RECORDING_DURATION = float(os.getenv("VAD_MAX_RECORDING_DURATION", "30.0"))
VAD_PRE_ROLL_DURATION = float(os.getenv("VAD_PRE_ROLL_DURATION", "0.3"))

# Audio Configuration (for VAD)
SAMPLE_RATE = 16000
CHANNELS = 1
AUDIO_DTYPE = "int16"

# Computed VAD values
FRAME_DURATION = VAD_FRAME_SIZE / SAMPLE_RATE

# Whisper language names -> Supertonic language codes
LANGUAGE_CODES = {
    "english": "en",
    "korean": "ko",
    "japanese": "ja",
    "arabic": "ar",
    "bulgarian": "bg",
    "czech": "cs",
    "danish": "da",
    "german": "de",
    "greek": "el",
    "spanish": "es",
    "estonian": "et",
    "finnish": "fi",
    "french": "fr",
    "hindi": "hi",
    "croatian": "hr",
    "hungarian": "hu",
    "indonesian": "id",
    "italian": "it",
    "lithuanian": "lt",
    "latvian": "lv",
    "dutch": "nl",
    "polish": "pl",
    "portuguese": "pt",
    "romanian": "ro",
    "russian": "ru",
    "slovak": "sk",
    "slovenian": "sl",
    "swedish": "sv",
    "turkish": "tr",
    "ukrainian": "uk",
    "vietnamese": "vi",
}


def resolve_language(language: str | None) -> str:
    """Convert a detected language name into a Supertonic language code."""

    if not language:
        return "na"

    normalized = language.strip().lower()

    if normalized in LANGUAGE_CODES.values():
        return normalized

    return LANGUAGE_CODES.get(normalized, "na")
