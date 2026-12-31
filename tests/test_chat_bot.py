import csv
import unittest
from contextlib import redirect_stdout
from decimal import Decimal
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import List
from unittest.mock import Mock, patch

import tiktoken
from openai.types.chat import ChatCompletionMessageParam

from chat_bot import ChatBot, ChatBotConfigurationError
from cost_tracker import ModelPricing, calculate_cost, get_model_pricing
from token_counter import estimate_message_content_tokens
from usage_logger import LEGACY_USAGE_FIELDS, USAGE_FIELDS, UsageCsvLogger


def make_response(
    content,
    prompt_tokens=10,
    completion_tokens=4,
    cached_tokens=0,
    cache_write_tokens=0,
):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            prompt_tokens_details=SimpleNamespace(
                cached_tokens=cached_tokens,
                cache_write_tokens=cache_write_tokens,
            ),
        ),
    )


class ChatBotTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.pricing = ModelPricing(
            input_usd_per_million=Decimal("0.10"),
            cached_input_usd_per_million=Decimal("0.01"),
            cache_write_usd_per_million=Decimal("0.125"),
            output_usd_per_million=Decimal("0.50"),
        )
        self.usage_logger = Mock()
        self.bot = ChatBot(
            client=self.client,
            model="gpt-6-luna",
            pricing=self.pricing,
            usage_logger=self.usage_logger,
        )

    def test_system_message_can_be_customized(self):
        bot = ChatBot(
            client=self.client,
            model="gpt-6-luna",
            pricing=self.pricing,
            system_message="Act as a patient Python tutor.",
            usage_logger=Mock(),
        )

        self.assertEqual(bot.messages[0].get("content"), "Act as a patient Python tutor.")

    def test_keeps_conversation_history_and_counts_tokens(self):
        self.client.chat.completions.create.side_effect = [
            make_response(
                "Hello!",
                prompt_tokens=10,
                completion_tokens=3,
                cached_tokens=2,
                cache_write_tokens=1,
            ),
            make_response(
                "You said hello.",
                prompt_tokens=18,
                completion_tokens=5,
                cached_tokens=4,
            ),
        ]

        self.assertEqual(self.bot.respond("Hello"), "Hello!")
        self.assertEqual(self.bot.respond("What did I say?"), "You said hello.")

        second_request = self.client.chat.completions.create.call_args_list[1]
        messages = second_request.kwargs["messages"]
        self.assertEqual(
            [message["role"] for message in messages],
            ["system", "user", "assistant", "user"],
        )
        self.assertEqual(messages[2]["content"], "Hello!")
        self.assertEqual(self.bot.last_usage.input_tokens, 18)
        self.assertEqual(self.bot.conversation_usage.input_tokens, 28)
        self.assertEqual(self.bot.conversation_usage.output_tokens, 8)
        self.assertEqual(self.bot.conversation_usage.total_tokens, 36)
        self.assertGreater(self.bot.last_estimated_input_tokens, 0)
        self.assertEqual(
            self.bot.last_estimated_input_tokens,
            estimate_message_content_tokens(
                messages,
                model="gpt-6-luna",
            ),
        )
        last_cost = self.bot.last_cost
        if last_cost is None:
            self.fail("Expected a cost estimate for gpt-6-luna.")
        self.assertEqual(last_cost.total_usd, Decimal("0.000003940"))
        self.assertEqual(self.bot.session_cost.total_usd, Decimal("0.000006285"))

    def test_reset_starts_a_new_conversation_and_token_count(self):
        self.client.chat.completions.create.return_value = make_response("Hi")
        self.bot.respond("Hello")

        self.bot.reset_conversation()

        self.assertEqual(len(self.bot.messages), 1)
        self.assertEqual(self.bot.messages[0]["role"], "system")
        self.assertEqual(self.bot.conversation_usage.total_tokens, 0)
        self.assertEqual(self.bot.last_estimated_input_tokens, 0)
        self.assertEqual(self.bot.session_cost.total_usd, Decimal("0"))

    def test_limits_requests_and_history_to_recent_turns(self):
        self.client.chat.completions.create.side_effect = [
            make_response("First reply"),
            make_response("Second reply"),
        ]
        bot = ChatBot(
            client=self.client,
            model="gpt-6-luna",
            pricing=self.pricing,
            usage_logger=Mock(),
            max_history_turns=2,
        )

        bot.respond("First")
        bot.respond("Second")

        second_request_messages = (
            self.client.chat.completions.create.call_args_list[1].kwargs[
                "messages"
            ]
        )
        self.assertEqual(
            [message["role"] for message in second_request_messages],
            ["system", "user", "assistant", "user"],
        )
        self.assertEqual(second_request_messages[1]["content"], "First")
        self.assertEqual(second_request_messages[2]["content"], "First reply")
        self.assertEqual(
            bot.last_estimated_input_tokens,
            estimate_message_content_tokens(
                second_request_messages,
                model="gpt-6-luna",
            ),
        )
        self.assertEqual(len(bot.messages), 5)

    def test_summarizes_archived_history_and_logs_summary_usage(self):
        self.client.chat.completions.create.side_effect = [
            make_response("First reply"),
            make_response("Second reply"),
            make_response("The user greeted the assistant."),
            make_response("Third reply"),
        ]
        bot = ChatBot(
            client=self.client,
            model="gpt-6-luna",
            pricing=self.pricing,
            usage_logger=self.usage_logger,
            max_history_turns=2,
        )

        bot.respond("First")
        bot.respond("Second")
        self.assertEqual(bot.respond("Third"), "Third reply")

        summary_request = (
            self.client.chat.completions.create.call_args_list[2].kwargs[
                "messages"
            ]
        )
        self.assertIn("First reply", summary_request[1]["content"])
        chat_request = (
            self.client.chat.completions.create.call_args_list[3].kwargs[
                "messages"
            ]
        )
        self.assertIn("The user greeted the assistant.", chat_request[0]["content"])
        self.assertEqual(
            [message["role"] for message in chat_request],
            ["system", "user", "assistant", "user"],
        )
        self.assertEqual(chat_request[1]["content"], "Second")
        self.assertEqual(chat_request[3]["content"], "Third")
        self.assertNotIn("First", str(bot.messages))
        self.assertEqual(
            [
                call.args[0]["request_type"]
                for call in self.usage_logger.append_turn.call_args_list
            ],
            ["chat", "chat", "summarization", "chat"],
        )
        self.assertEqual(bot.conversation_usage.total_tokens, 56)
        final_row = self.usage_logger.append_turn.call_args_list[-1].args[0]
        self.assertEqual(final_row["session_total_tokens"], "56")

    def test_failed_summary_does_not_discard_old_history(self):
        self.client.chat.completions.create.side_effect = [
            make_response("First reply"),
            make_response("Second reply"),
            SimpleNamespace(choices=[], usage=None),
        ]
        bot = ChatBot(
            client=self.client,
            model="gpt-6-luna",
            pricing=self.pricing,
            usage_logger=Mock(),
            max_history_turns=2,
        )
        bot.respond("First")
        bot.respond("Second")
        history_before_summary = list(bot.messages)

        with self.assertRaisesRegex(RuntimeError, "no choices for summarization"):
            bot.respond("Third")

        self.assertEqual(bot.messages, history_before_summary)
        self.assertEqual(bot.summary, "")

    def test_history_limit_must_be_positive(self):
        with self.assertRaisesRegex(ChatBotConfigurationError, "positive integer"):
            ChatBot(
                client=self.client,
                model="gpt-6-luna",
                pricing=self.pricing,
                max_history_turns=0,
            )

    def test_history_limit_can_be_configured_from_environment(self):
        with patch.dict(
            "chat_bot.os.environ",
            {"OPENAI_MAX_HISTORY_TURNS": "3"},
        ):
            bot = ChatBot(
                client=self.client,
                model="gpt-6-luna",
                pricing=self.pricing,
                usage_logger=Mock(),
            )

        self.assertEqual(bot.max_history_turns, 3)

    def test_empty_message_is_rejected_without_calling_api(self):
        with self.assertRaises(ValueError):
            self.bot.respond("  ")

        self.client.chat.completions.create.assert_not_called()

    def test_missing_choices_are_reported_without_changing_history(self):
        self.client.chat.completions.create.return_value = SimpleNamespace(
            choices=[],
            usage=None,
        )

        with self.assertRaisesRegex(RuntimeError, "no choices"):
            self.bot.respond("Hello")

        self.assertEqual(len(self.bot.messages), 1)

    def test_prints_only_the_assistant_reply_and_still_logs_usage(self):
        self.client.chat.completions.create.return_value = make_response("Hi")
        output = StringIO()

        with patch("builtins.input", side_effect=["Hello", "/new", "/quit"]):
            with redirect_stdout(output):
                self.bot.run()

        self.assertIn("Assistant: Hi", output.getvalue())
        self.assertNotIn("tokens", output.getvalue().lower())
        self.assertNotIn("cost", output.getvalue().lower())
        self.usage_logger.append_turn.assert_called_once()


class TokenCounterTests(unittest.TestCase):
    def test_estimates_message_content_with_fallback_for_unknown_model(self):
        messages: List[ChatCompletionMessageParam] = [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hello there!"},
        ]
        encoding = tiktoken.get_encoding("o200k_base")
        expected = sum(
            len(encoding.encode(content, disallowed_special=()))
            for content in ("Be concise.", "Hello there!")
        )

        count = estimate_message_content_tokens(messages, model="unknown-model")
        self.assertEqual(count, expected)

    def test_explicit_encoding_overrides_model_mapping(self):
        messages: List[ChatCompletionMessageParam] = [
            {"role": "user", "content": "Hello there!"}
        ]

        count = estimate_message_content_tokens(
            messages,
            model="unknown-model",
            encoding_name="o200k_base",
        )
        self.assertGreater(count, 0)


class CostTrackerTests(unittest.TestCase):
    def test_default_pricing_is_available_for_current_model(self):
        pricing = get_model_pricing("gpt-6-luna", environ={})

        self.assertIsNotNone(pricing)
        if pricing is None:
            self.fail("Expected default pricing for gpt-6-luna.")
        self.assertEqual(pricing.input_usd_per_million, Decimal("0.10"))
        self.assertEqual(pricing.output_usd_per_million, Decimal("0.50"))

    def test_calculates_cost_with_cached_and_cache_write_rates(self):
        pricing = ModelPricing(
            input_usd_per_million=Decimal("0.10"),
            cached_input_usd_per_million=Decimal("0.01"),
            cache_write_usd_per_million=Decimal("0.125"),
            output_usd_per_million=Decimal("0.50"),
        )

        cost = calculate_cost(
            prompt_tokens=100,
            completion_tokens=50,
            cached_input_tokens=20,
            cache_write_tokens=10,
            pricing=pricing,
        )

        self.assertEqual(cost.input_usd, Decimal("0.000007"))
        self.assertEqual(cost.cached_input_usd, Decimal("0.0000002"))
        self.assertEqual(cost.cache_write_usd, Decimal("0.00000125"))
        self.assertEqual(cost.output_usd, Decimal("0.000025"))
        self.assertEqual(cost.total_usd, Decimal("0.00003345"))

    def test_custom_model_requires_all_rates(self):
        self.assertIsNone(get_model_pricing("custom-model", environ={}))
        with self.assertRaisesRegex(ValueError, "all four"):
            get_model_pricing(
                "custom-model",
                environ={"OPENAI_INPUT_USD_PER_MILLION": "1.0"},
            )


class UsageCsvLoggerTests(unittest.TestCase):
    def test_appends_turns_with_session_and_cumulative_usage(self):
        client = Mock()
        client.chat.completions.create.side_effect = [
            make_response("First reply", prompt_tokens=10, completion_tokens=3),
            make_response("Second reply", prompt_tokens=20, completion_tokens=5),
            make_response("New session", prompt_tokens=8, completion_tokens=2),
        ]

        with TemporaryDirectory() as temp_directory:
            path = Path(temp_directory) / "logs" / "usage.csv"
            bot = ChatBot(
                client=client,
                model="gpt-6-luna",
                pricing=ModelPricing(
                    input_usd_per_million=Decimal("0.10"),
                    cached_input_usd_per_million=Decimal("0.01"),
                    cache_write_usd_per_million=Decimal("0.125"),
                    output_usd_per_million=Decimal("0.50"),
                ),
                usage_logger=UsageCsvLogger(path),
            )
            first_session_id = bot.session_id

            bot.respond("First")
            bot.respond("Second")
            bot.reset_conversation()
            second_session_id = bot.session_id
            bot.respond("Third")

            with path.open(newline="", encoding="utf-8") as csv_file:
                rows = list(csv.DictReader(csv_file))

        self.assertEqual([row["turn"] for row in rows], ["1", "2", "1"])
        self.assertEqual(
            [row["request_type"] for row in rows],
            ["chat", "chat", "chat"],
        )
        self.assertEqual(
            [row["session_id"] for row in rows],
            [first_session_id, first_session_id, second_session_id],
        )
        self.assertEqual(rows[1]["session_total_tokens"], "38")
        self.assertEqual(rows[2]["session_total_tokens"], "10")
        self.assertEqual(
            Decimal(rows[1]["session_cost_usd"]),
            Decimal("0.000007"),
        )
        self.assertNotIn("First", str(rows))
        self.assertNotIn("First reply", str(rows))

    def test_migrates_legacy_csv_before_logging_new_request_types(self):
        with TemporaryDirectory() as temp_directory:
            path = Path(temp_directory) / "usage.csv"
            legacy_row = {field: "" for field in LEGACY_USAGE_FIELDS}
            legacy_row.update({"session_id": "old-session", "turn": "1"})
            with path.open("w", newline="", encoding="utf-8") as csv_file:
                writer = csv.DictWriter(
                    csv_file,
                    fieldnames=LEGACY_USAGE_FIELDS,
                )
                writer.writeheader()
                writer.writerow(legacy_row)

            new_row = {field: "" for field in USAGE_FIELDS}
            new_row.update(
                {
                    "session_id": "new-session",
                    "turn": "2",
                    "request_type": "summarization",
                }
            )
            UsageCsvLogger(path).append_turn(new_row)

            with path.open(newline="", encoding="utf-8") as csv_file:
                rows = list(csv.DictReader(csv_file))

        self.assertEqual(
            [row["request_type"] for row in rows],
            ["chat", "summarization"],
        )


if __name__ == "__main__":
    unittest.main()
