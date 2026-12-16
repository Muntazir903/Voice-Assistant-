import logging
import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

# Configuration
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("GROQ_API_KEY")


def log_config():
    logs_dir = BASE_DIR / "logs"
    logs_dir.mkdir(exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(logs_dir / "app.log"),
        ],
    )

    logger = logging.getLogger(__name__)
    return logger


def initialize_client() -> Groq:
    """Initialize the Groq API client."""

    if not API_KEY:
        raise ValueError("GROQ_API_KEY is missing. Check your .env file.")

    return Groq(api_key=API_KEY, timeout=60.0)
