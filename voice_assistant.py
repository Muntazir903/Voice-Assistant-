import utility
from stt import SpeechRecognizer
from tts import SpeechSynthesizer
from agent_brain import VoiceAgent

logger = utility.log_config("voice_assistant.log")


class VoiceAssistant:
    """Coordinate speech recognition, reasoning, and speech synthesis."""

    def __init__(self):
        logger.info("Initializing voice assistant...")

        # Initialize the Groq client once and share it.
        self.client = utility.initialize_client()

        # Initialize application components.
        self.recognizer = SpeechRecognizer(self.client)
        self.agent = VoiceAgent(self.client)
        self.speaker = SpeechSynthesizer()

        logger.info("Voice assistant initialized successfully.")

    def handle_command(self, text: str) -> bool:
        """Handle supported voice commands."""

        command = text.strip().lower()

        if command in {"reset conversation", "reset history"}:
            self.agent.conversation.reset()
            print("Conversation history cleared.")
            return True

        if command in {"exit assistant", "stop assistant", "quit assistant"}:
            raise KeyboardInterrupt

        return False

    def process_interaction(self) -> None:
        """Process one complete voice interaction."""

        try:
            # Step 1: Record audio.
            print("\nListening... Speak now.")

            audio_path = self.recognizer.record_audio()

            # Step 2: Convert audio into text.
            transcription = self.recognizer.transcribe(audio_path)

            if not transcription.text:
                print("No speech detected. Please try again.")
                return

            print(f"\nYou: {transcription.text}")
            print(f"Detected language: {transcription.language}")

            if self.handle_command(transcription.text):
                return

            # Step 3: Generate AI response.
            result = self.agent.generate_response(
                user_message=transcription.text,
                language=transcription.language,
            )

            response = result["response"]

            print(f"\nAssistant: {response}")

            if result["needs_clarification"]:
                print("The assistant needs more information.")

            # Step 4: Convert response into speech.
            self.speaker.speak(
                text=response,
                language=transcription.language,
            )

        except KeyboardInterrupt:
            raise

        except (RuntimeError, ValueError, FileNotFoundError) as error:
            logger.error("Interaction failed: %s", error)
            print(f"\nError: {error}")

        except Exception:
            logger.exception("Unexpected interaction error.")
            print("\nAn unexpected error occurred. Check the logs.")

    def run(self) -> None:
        """Run the continuous voice assistant."""

        print("->> VOICE ASSISTANT STARTED")

        print("\nCommands:")
        print("- Speak normally to interact.")
        print("- Say 'reset conversation' to clear history.")
        print("- Press Ctrl+C to exit.")

        try:
            while True:
                self.process_interaction()

        except KeyboardInterrupt:
            print("\n\nVoice assistant stopped.")

        finally:
            logger.info("Voice assistant stopped.")


def main() -> None:
    """Application entry point."""

    try:
        assistant = VoiceAssistant()
        assistant.run()

    except KeyboardInterrupt:
        print("\nInitialization cancelled.")

    except Exception as error:
        logger.exception("Voice assistant initialization failed.")
        print(f"\nCould not start voice assistant: {error}")


if __name__ == "__main__":
    main()
