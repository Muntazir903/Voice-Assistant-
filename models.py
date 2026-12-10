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
