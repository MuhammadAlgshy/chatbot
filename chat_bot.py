"""A conversational terminal chatbot powered by the OpenAI API."""

import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
from uuid import uuid4

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
)

from cost_tracker import (
    CostBreakdown,
    ModelPricing,
    calculate_cost,
    get_model_pricing,
)
from token_counter import estimate_message_content_tokens
from usage_logger import UsageCsvLogger

load_dotenv()


class ChatBotConfigurationError(ValueError):
    """Raised when required chatbot configuration is missing."""


@dataclass
class TokenUsage:
    """Token usage reported by the API."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    def add(self, other: "TokenUsage") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.total_tokens += other.total_tokens

class ChatBot:
    """Manage a single in-memory conversation with an OpenAI chat model."""

    DEFAULT_MODEL = "gpt-6-luna"
    MAX_COMPLETION_TOKENS = 200
    DEFAULT_MAX_HISTORY_TURNS = 10
    SUMMARY_INSTRUCTIONS = (
        "Update a concise memory of the conversation. Preserve durable facts, "
        "user preferences, decisions, ongoing tasks, and unresolved questions. "
        "Incorporate the previous memory and the newly archived exchanges. "
        "Do not answer the user. Return only the updated memory."
    )
    DEFAULT_SYSTEM_MESSAGE = (
        "You are a helpful, professional assistant. "
        "Answer clearly and concisely."
    )

    def __init__(
        self,
        client: Optional[OpenAI] = None,
        model: Optional[str] = None,
        pricing: Optional[ModelPricing] = None,
        usage_logger: Optional[UsageCsvLogger] = None,
        system_message: Optional[str] = None,
        max_history_turns: Optional[int] = None,
    ) -> None:
        if client is None:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ChatBotConfigurationError(
                    "OPENAI_API_KEY is not set. Copy .env.example to .env "
                    "and add your API key."
                )
            client = OpenAI(api_key=api_key)
        assert client is not None

        self.client = client
        self.model = model or os.getenv("OPENAI_MODEL") or self.DEFAULT_MODEL
        configured_system_message = (
            system_message
            if system_message is not None
            else os.getenv("OPENAI_SYSTEM_MESSAGE")
        )
        self.system_message = (
            configured_system_message or self.DEFAULT_SYSTEM_MESSAGE
        ).strip()
        if max_history_turns is None:
            try:
                max_history_turns = int(
                    os.getenv(
                        "OPENAI_MAX_HISTORY_TURNS",
                        str(self.DEFAULT_MAX_HISTORY_TURNS),
                    )
                )
            except ValueError as error:
                raise ChatBotConfigurationError(
                    "OPENAI_MAX_HISTORY_TURNS must be a positive integer."
                ) from error
        if (
            not isinstance(max_history_turns, int)
            or isinstance(max_history_turns, bool)
            or max_history_turns < 1
        ):
            raise ChatBotConfigurationError(
                "OPENAI_MAX_HISTORY_TURNS must be a positive integer."
            )
        self.max_history_turns = max_history_turns
        self.token_encoding = os.getenv("OPENAI_TOKEN_ENCODING")
        try:
            self.pricing = (
                pricing if pricing is not None else get_model_pricing(self.model)
            )
        except ValueError as error:
            raise ChatBotConfigurationError(str(error)) from error
        self.usage_logger = (
            usage_logger if usage_logger is not None else UsageCsvLogger()
        )
        self._start_new_conversation()

    def _start_new_conversation(self) -> None:
        self.session_id = str(uuid4())
        self.turn_number = 0
        system_message: ChatCompletionSystemMessageParam = {
            "role": "system",
            "content": self.system_message,
        }
        self.messages: List[ChatCompletionMessageParam] = [system_message]
        self.summary = ""
        self.last_usage = TokenUsage()
        self.last_estimated_input_tokens = 0
        self.last_cost: Optional[CostBreakdown] = None
        self.conversation_usage = TokenUsage()
        self.session_cost = CostBreakdown()

    def reset_conversation(self) -> None:
        """Clear the current conversation and its token totals."""
        self._start_new_conversation()

    def respond(self, user_input: str) -> str:
        """Send a message with conversation history and return the reply."""
        content = user_input.strip()
        if not content:
            raise ValueError("Message cannot be empty.")

        user_message: ChatCompletionUserMessageParam = {
            "role": "user",
            "content": content,
        }
        next_turn = self.turn_number + 1
        self._summarize_old_history(next_turn)

        prior_message_limit = 2 * (self.max_history_turns - 1)
        prior_messages = self.messages[1:]
        if prior_message_limit:
            prior_messages = prior_messages[-prior_message_limit:]
        else:
            prior_messages = []
        request_system_message = self.messages[0]
        if self.summary:
            request_system_message = {
                "role": "system",
                "content": (
                    f"{self.system_message}\n\n"
                    "Earlier conversation summary (context only):\n"
                    f"{self.summary}"
                ),
            }
        request_messages: List[ChatCompletionMessageParam] = [
            request_system_message,
            *prior_messages,
            user_message,
        ]
        self.last_estimated_input_tokens = estimate_message_content_tokens(
            request_messages,
            model=self.model,
            encoding_name=self.token_encoding,
        )
        response = self.client.chat.completions.create(
            model=self.model,
            messages=request_messages,
            n=1,
            max_completion_tokens=self.MAX_COMPLETION_TOKENS,
            reasoning_effort="none",
        )
        if not response.choices:
            raise RuntimeError("The model returned no choices.")

        answer = response.choices[0].message.content
        if answer is None:
            raise RuntimeError("The model returned no text response.")
        usage, cached_tokens, cache_write_tokens = self._extract_usage(
            response
        )
        turn_cost = self._calculate_cost(
            usage,
            cached_tokens,
            cache_write_tokens,
        )

        assistant_message: ChatCompletionAssistantMessageParam = {
            "role": "assistant",
            "content": answer,
        }
        self.messages.extend([user_message, assistant_message])
        message_history_limit = 2 * self.max_history_turns
        if len(self.messages) > 1 + message_history_limit:
            self.messages = [
                self.messages[0],
                *self.messages[-message_history_limit:],
            ]
        self.last_usage = usage
        self.last_cost = turn_cost
        self.turn_number = next_turn
        self._record_usage(
            request_type="chat",
            turn_number=self.turn_number,
            usage=usage,
            estimated_input_tokens=self.last_estimated_input_tokens,
            cached_tokens=cached_tokens,
            cache_write_tokens=cache_write_tokens,
            cost=turn_cost,
        )

        return answer

    def _summarize_old_history(self, turn_number: int) -> None:
        history_turns = (len(self.messages) - 1) // 2
        if history_turns < self.max_history_turns:
            return

        turns_to_summarize = max(1, self.max_history_turns // 2)
        message_count = 2 * turns_to_summarize
        archived_messages = self.messages[1 : 1 + message_count]
        conversation_text = "\n".join(
            f"{message['role'].title()}: {message['content']}"
            for message in archived_messages
        )
        prior_summary = self.summary or "(No earlier summary.)"
        summary_request: List[ChatCompletionMessageParam] = [
            {
                "role": "system",
                "content": self.SUMMARY_INSTRUCTIONS,
            },
            {
                "role": "user",
                "content": (
                    f"Previous memory:\n{prior_summary}\n\n"
                    f"Newly archived exchanges:\n{conversation_text}"
                ),
            },
        ]
        estimated_input_tokens = estimate_message_content_tokens(
            summary_request,
            model=self.model,
            encoding_name=self.token_encoding,
        )
        response = self.client.chat.completions.create(
            model=self.model,
            messages=summary_request,
            n=1,
            max_completion_tokens=self.MAX_COMPLETION_TOKENS,
            reasoning_effort="none",
        )
        if not response.choices:
            raise RuntimeError("The model returned no choices for summarization.")
        summary = response.choices[0].message.content
        if summary is None or not summary.strip():
            raise RuntimeError("The model returned no text summary.")
        usage, cached_tokens, cache_write_tokens = self._extract_usage(response)
        cost = self._calculate_cost(usage, cached_tokens, cache_write_tokens)

        self.summary = summary.strip()
        del self.messages[1 : 1 + message_count]
        self._record_usage(
            request_type="summarization",
            turn_number=turn_number,
            usage=usage,
            estimated_input_tokens=estimated_input_tokens,
            cached_tokens=cached_tokens,
            cache_write_tokens=cache_write_tokens,
            cost=cost,
        )

    @staticmethod
    def _extract_usage(response) -> Tuple[TokenUsage, int, int]:
        usage = response.usage
        if usage is None:
            raise RuntimeError("The API response did not include token usage.")
        prompt_details = usage.prompt_tokens_details
        cached_tokens = (
            prompt_details.cached_tokens
            if prompt_details and prompt_details.cached_tokens is not None
            else 0
        )
        cache_write_tokens = (
            prompt_details.cache_write_tokens
            if prompt_details and prompt_details.cache_write_tokens is not None
            else 0
        )
        token_usage = TokenUsage(
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
        )
        return token_usage, cached_tokens, cache_write_tokens

    def _calculate_cost(
        self,
        usage: TokenUsage,
        cached_tokens: int,
        cache_write_tokens: int,
    ) -> Optional[CostBreakdown]:
        if self.pricing is None:
            return None
        return calculate_cost(
            prompt_tokens=usage.input_tokens,
            completion_tokens=usage.output_tokens,
            cached_input_tokens=cached_tokens,
            cache_write_tokens=cache_write_tokens,
            pricing=self.pricing,
        )

    def _record_usage(
        self,
        request_type: str,
        turn_number: int,
        usage: TokenUsage,
        estimated_input_tokens: int,
        cached_tokens: int,
        cache_write_tokens: int,
        cost: Optional[CostBreakdown],
    ) -> None:
        self.conversation_usage.add(usage)
        if cost is not None:
            self.session_cost.add(cost)
        usage_row = self._usage_csv_row(
            request_type=request_type,
            turn_number=turn_number,
            usage=usage,
            estimated_input_tokens=estimated_input_tokens,
            cached_tokens=cached_tokens,
            cache_write_tokens=cache_write_tokens,
            cost=cost,
        )
        try:
            self.usage_logger.append_turn(usage_row)
        except OSError as error:
            print(f"Could not write usage CSV: {error}", file=sys.stderr)

    def _usage_csv_row(
        self,
        request_type: str,
        turn_number: int,
        usage: TokenUsage,
        estimated_input_tokens: int,
        cached_tokens: int,
        cache_write_tokens: int,
        cost: Optional[CostBreakdown],
    ) -> Dict[str, str]:
        cost_fields = (
            {
                "input_cost_usd": format(cost.input_usd, "f"),
                "cached_input_cost_usd": format(
                    cost.cached_input_usd, "f"
                ),
                "cache_write_cost_usd": format(
                    cost.cache_write_usd, "f"
                ),
                "output_cost_usd": format(cost.output_usd, "f"),
                "turn_cost_usd": format(cost.total_usd, "f"),
                "session_cost_usd": format(self.session_cost.total_usd, "f"),
            }
            if cost is not None
            else {
                "input_cost_usd": "",
                "cached_input_cost_usd": "",
                "cache_write_cost_usd": "",
                "output_cost_usd": "",
                "turn_cost_usd": "",
                "session_cost_usd": "",
            }
        )
        return {
            "session_id": self.session_id,
            "turn": str(turn_number),
            "request_type": request_type,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model": self.model,
            "estimated_input_tokens": str(estimated_input_tokens),
            "input_tokens": str(usage.input_tokens),
            "cached_input_tokens": str(cached_tokens),
            "cache_write_tokens": str(cache_write_tokens),
            "output_tokens": str(usage.output_tokens),
            "total_tokens": str(usage.total_tokens),
            **cost_fields,
            "session_input_tokens": str(self.conversation_usage.input_tokens),
            "session_output_tokens": str(self.conversation_usage.output_tokens),
            "session_total_tokens": str(self.conversation_usage.total_tokens),
        }

    @staticmethod
    def _print_help() -> None:
        print(
            "Commands:\n"
            "  /new       Start a fresh conversation\n"
            "  /help      Show available commands\n"
            "  /quit      Exit the chatbot"
        )

    def run(self) -> None:
        """Run the interactive terminal chat loop."""
        print(f"AI Chatbot ({self.model})")
        print("Type /help for commands.")

        while True:
            try:
                user_input = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if not user_input:
                continue

            command = user_input.lower()
            if command in {"/quit", "/exit"}:
                break
            if command == "/help":
                self._print_help()
                continue
            if command == "/new":
                self.reset_conversation()
                print("Started a new conversation.")
                continue
            if command.startswith("/"):
                print("Unknown command. Type /help to see available commands.")
                continue

            try:
                answer = self.respond(user_input)
            except OpenAIError as error:
                print(f"OpenAI request failed: {error}")
                continue

            print(f"\nAssistant: {answer}")

        print("Goodbye!")


def main() -> int:
    """Start the chatbot and return an appropriate process exit code."""
    try:
        ChatBot().run()
    except ChatBotConfigurationError as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
