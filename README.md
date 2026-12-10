# Voice Assistant

A conversational voice assistant using Groq for speech recognition and reasoning, with Supertonic for text-to-speech synthesis.

## Features

- **Speech Recognition**: Groq Whisper (whisper-large-v3-turbo)
- **AI Reasoning**: Groq GPT-OSS for conversational responses
- **Speech Synthesis**: Local Supertonic TTS
- **Multi-language Support**: Auto-detects language and responds accordingly
- **Conversation Memory**: Maintains context across interactions

## Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Configuration

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_api_key_here

# Optional (defaults shown)
GROQ_STT_MODEL=whisper-large-v3-turbo
GROQ_LLM_MODEL=openai/gpt-oss-120b
STT_LANGUAGE=auto
TTS_VOICE=M1
TTS_SPEED=1.0
TTS_STEPS=5
```

## Usage

```bash
python voice_assistant.py
```

**Voice Commands:**
- "reset conversation" - Clear conversation history
- "exit assistant" / "stop assistant" - Quit the application
- Ctrl+C - Exit at any time

## Project Structure

- `voice_assistant.py` - Main application entry point
- `agent_brain.py` - AI reasoning and conversation management
- `stt.py` - Speech recognition (Groq Whisper)
- `tts.py` - Speech synthesis (Supertonic)
- `models.py` - Model and language configurations
- `utility.py` - Shared utilities and logging
- `system_prompt.txt` - AI system instructions
