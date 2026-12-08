import argparse
import logging
import os
import time
from datetime import datetime
from pathlib import Path

import sounddevice as sd
from dotenv import load_dotenv
from groq import Groq, APIConnectionError, APIStatusError, RateLimitError
from scipy.io.wavfile import write

#   Configuration

BASE_DIR = Path(__file__).resolve().parent
RECORDINGS_DIR = BASE_DIR / "recordings"

SAMPLE_RATE = 16000
CHANNELS = 1
DURATION = 5

load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("GROQ_API_KEY")
MODEL1 = os.getenv("GROQ_MODEL1")
MODEL2 = os.getenv("GROQ_MODEL2")


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(BASE_DIR / "stt.log"),
    ],
)

logger = logging.getLogger(__name__)


# CLI Arguments
def parse_arguments():
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Speech-to-Text using Groq API")

    parser.add_argument(
        "--operation",
        choices=["transcribe", "translate", "both"],
        default="transcribe",
        help="Operation to perform: transcribe, translate, or both",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=MODEL1,
        help="Model to use for the operation",
    )
    parser.add_argument(
        "--file",
        type=Path,
        help="Audio file to process (if not provided, records from microphone)",
    )

    args = parser.parse_args()

    return args


# Initialize Groq
def initialize_client() -> Groq:
    """Initialize the Groq API client."""

    if not API_KEY:
        raise ValueError("GROQ_API_KEY is missing. Check your .env file.")

    return Groq(api_key=API_KEY, timeout=60.0)


# Record Audio
def record_audio() -> Path:
    """Record five seconds of microphone input."""

    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)

    filename = f"recording_{datetime.now():%Y%m%d_%H%M%S}.wav"

    audio_path = RECORDINGS_DIR / filename

    print("\nSpeak now... Recording started!")

    try:
        audio = sd.rec(
            int(DURATION * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="int16",
        )

        sd.wait()

    except sd.PortAudioError as error:
        raise RuntimeError(f"Microphone recording failed: {error}") from error

    write(str(audio_path), SAMPLE_RATE, audio)

    print(f"Recording saved: {audio_path.name}")

    return audio_path


# Generic Groq Audio Handler
def handle_groq_audio_request(
    client: Groq,
    audio_path: Path,
    model: str,
    request_type: str = "transcription",
) -> tuple[str, float]:

    start_time = time.perf_counter()
    try:
        with audio_path.open("rb") as audio_file:
            if request_type == "transcription":
                response = client.audio.transcriptions.create(
                    file=audio_file,
                    model=model,
                    response_format="json",
                    temperature=0.0,
                    language="ur",
                )
            elif request_type == "translation":
                response = client.audio.translations.create(
                    file=audio_file,
                    model=model,
                    response_format="json",
                    temperature=0.0,
                )
            else:
                raise ValueError(f"Invalid request_type: {request_type}")

        latency = time.perf_counter() - start_time

        return response.text.strip(), latency

    except RateLimitError as error:
        raise RuntimeError("Groq rate limit exceeded. Try again later.") from error

    except APIConnectionError as error:
        raise RuntimeError(
            "Could not connect to Groq API. Check your internet."
        ) from error

    except APIStatusError as error:
        raise RuntimeError(f"Groq API returned HTTP {error.status_code}.") from error


# Process Audio Operation
def process_audio_operation(
    client: Groq,
    audio_path: Path,
    model: str,
    operation: str,
) -> None:
    """Handle transcription or translation operation with display and logging."""

    request_type = "transcription" if operation == "transcribe" else "translation"
    label = "TRANSCRIPTION" if operation == "transcribe" else "TRANSLATION"

    print(f"\n{operation.capitalize()}ing audio...")

    result, latency = handle_groq_audio_request(
        client=client,
        audio_path=audio_path,
        model=model,
        request_type=request_type,
    )

    print(f"->> {label} RESULT")
    print(f"\nModel: {model}")
    print(f"\n{label}: {result or '[No speech detected]'}")
    print(f"\nAPI Latency: {latency:.3f} seconds")

    logger.info(
        "Model: %s | API latency: %.3f seconds | Audio: %s",
        model,
        latency,
        audio_path.name,
    )


# Main Application
def main() -> None:
    """Run the speech-to-text CLI application."""

    args = parse_arguments()

    print("->> GROQ SPEECH-TO-TEXT TEST")

    try:
        client = initialize_client()

        # Select audio source
        if args.file:
            audio_path = args.file.expanduser().resolve()
            if not audio_path.exists():
                raise FileNotFoundError(f"Audio file not found: {audio_path}")
            print(f"\nUsing audio file: {audio_path}")
        else:
            audio_path = record_audio()

        # Perform operations
        if args.operation == "both":
            process_audio_operation(client, audio_path, args.model, "transcribe")
            process_audio_operation(client, audio_path, args.model, "translate")
        else:
            process_audio_operation(client, audio_path, args.model, args.operation)

        print("\nTest completed successfully!")

    except (ValueError, RuntimeError) as error:
        logger.error("%s", error)

    except KeyboardInterrupt:
        print("\nOperation cancelled.")

    except Exception:
        logger.exception("Unexpected error occurred.")


if __name__ == "__main__":
    main()


