import json
import logging
from pathlib import Path

from groq import (
    Groq,
    APIConnectionError,
    APIStatusError,
    RateLimitError,
)

import utility
import models

# Configuration
MODEL = models.GROQ_LLM_MODEL
MAX_HISTORY_TURNS = 10
MAX_COMPLETION_TOKENS = 500

logger = utility.log_config("agent_brain.log")

# Structured response schema
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "response": {
            "type": "string",
            "description": "The assistant's spoken response.",
        },
        "needs_clarification": {
            "type": "boolean",
            "description": ("True when the user's request needs clarification."),
        },
    },
    "required": [
        "response",
        "needs_clarification",
    ],
    "additionalProperties": False,
}


# System prompt loader
def load_system_prompt() -> str:
    """Load the base assistant instructions from system_prompt.txt."""

    prompt_path = utility.BASE_DIR / "system_prompt.txt"

    if not prompt_path.exists():
        raise FileNotFoundError(f"System prompt not found: {prompt_path}")

    prompt = prompt_path.read_text(encoding="utf-8").strip()

    if not prompt:
        raise ValueError("system_prompt.txt cannot be empty.")

    return prompt


# Language instruction builder
def build_language_instruction(language: str | None) -> str:
    """Create instructions for responding in the detected language."""

    if not language or language.lower() == "unknown":
        return (
            "Identify the language used in the user's latest message "
            "and respond in that same language."
        )

    normalized = language.strip().lower()
    language_name = models.LANGUAGE_CODES.get(normalized)

    if not language_name:
        language_name = language.strip()

    return (
        f"The user's spoken language was detected as {language_name}. "
        f"Respond in {language_name}. "
        "Do not switch languages unless the user explicitly requests it. "
        "Keep your response natural, concise, and suitable for speaking aloud."
    )


# Conversation manager
class ConversationManager:
    """Maintain recent user and assistant conversation exchanges."""

    def __init__(self, max_history_turns: int = MAX_HISTORY_TURNS):
        if max_history_turns < 1:
            raise ValueError("max_history_turns must be at least 1.")

        self.history: list[dict[str, str]] = []
        self.max_history_turns = max_history_turns

    def add_exchange(
        self,
        user_message: str,
        assistant_message: str,
    ) -> None:
        """Store a completed conversation exchange."""

        self.history.extend(
            [
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": assistant_message},
            ]
        )

        self._trim_history()

    def _trim_history(self) -> None:
        """Keep only the configured number of recent conversation turns."""

        max_messages = self.max_history_turns * 2
        self.history = self.history[-max_messages:]

    def reset(self) -> None:
        """Clear the conversation history."""

        self.history.clear()
        logger.info("Conversation history reset.")


# Voice agent
class VoiceAgent:
    """Generate conversational responses using Groq GPT-OSS."""

    def __init__(
        self,
        client: Groq,
        max_history_turns: int = MAX_HISTORY_TURNS,
    ):
        self.client = client
        self.model = MODEL
        self.conversation = ConversationManager(max_history_turns)

        self.system_prompt = load_system_prompt()

        logger.info("Voice agent initialized. Model: %s", self.model)

    def generate_response(
        self,
        user_message: str,
        language: str | None = None,
    ) -> dict[str, str | bool]:
        """Generate a structured response in the user's detected language."""

        if not isinstance(user_message, str) or not user_message.strip():
            raise ValueError("User message cannot be empty.")

        user_message = user_message.strip()

        language_instruction = build_language_instruction(language)

        messages = [
            {
                "role": "system",
                "content": (
                    f"{self.system_prompt}\n\n"
                    f"LANGUAGE INSTRUCTIONS:\n{language_instruction}"
                ),
            },
            *self.conversation.history,
            {
                "role": "user",
                "content": user_message,
            },
        ]

        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "voice_agent_response",
                        "strict": True,
                        "schema": RESPONSE_SCHEMA,
                    },
                },
                reasoning_effort="low",
                max_completion_tokens=MAX_COMPLETION_TOKENS,
            )

            if not completion.choices:
                raise RuntimeError("The AI model returned no choices.")

            content = completion.choices[0].message.content

            if not content:
                raise RuntimeError("The AI model returned an empty response.")

            result = json.loads(content)

            response_text = result.get("response")
            needs_clarification = result.get("needs_clarification")

            if not isinstance(response_text, str) or not response_text.strip():
                raise RuntimeError("The AI returned an invalid response.")

            if not isinstance(needs_clarification, bool):
                raise RuntimeError("The AI returned an invalid clarification flag.")

            response_text = response_text.strip()

            # Store only successfully validated exchanges.
            self.conversation.add_exchange(
                user_message,
                response_text,
            )

            logger.info(
                "Response generated successfully | Language: %s",
                language or "unknown",
            )

            return {
                "response": response_text,
                "needs_clarification": needs_clarification,
            }

        except RateLimitError as error:
            logger.error("Groq rate limit exceeded.")
            raise RuntimeError(
                "The AI service is busy. Please try again later."
            ) from error

        except APIConnectionError as error:
            logger.error("Groq connection failed.")
            raise RuntimeError(
                "Unable to connect to the AI service. Check your internet."
            ) from error

        except APIStatusError as error:
            logger.error(
                "Groq API returned HTTP %s.",
                error.status_code,
            )
            raise RuntimeError(
                f"The AI service returned HTTP {error.status_code}."
            ) from error

        except (json.JSONDecodeError, TypeError, KeyError) as error:
            logger.exception("Invalid response received from the AI model.")
            raise RuntimeError("Could not process the AI response.") from error
