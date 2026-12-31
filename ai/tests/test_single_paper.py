import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import enhance
from structure import Structure


class ReasoningEffortTests(unittest.TestCase):
    @patch("enhance.ChatOpenAI")
    @patch.dict("os.environ", OPENAI_API_KEY="test", clear=True)
    def test_effort_is_opt_in(self, client):
        client.return_value.with_structured_output.return_value = lambda value: value
        enhance.build_chain("gpt-6.3-astra")
        self.assertNotIn("reasoning_effort", client.call_args.kwargs)
        with patch.dict("os.environ", REASONING_EFFORT="medium"):
            enhance.build_chain("gpt-6.3-astra")
        self.assertEqual("medium", client.call_args.kwargs["reasoning_effort"])
        self.assertNotIn("max_retries", client.call_args.kwargs)
        with patch.dict("os.environ", REASONING_EFFORT="low"):
            enhance.build_chain("gpt-6.3-astra", test_one=True)
        self.assertEqual("low", client.call_args.kwargs["reasoning_effort"])
        self.assertEqual(0, client.call_args.kwargs["max_retries"])


class RetryTests(unittest.TestCase):
    @patch("enhance.time.sleep")
    def test_transient_provider_error_is_retried(self, sleep):
        chain = Mock()
        error = RuntimeError("HTTP 429: too many requests")
        chain.invoke.side_effect = [error, Structure(
            tldr="ok", motivation="why", method="how", result="what", conclusion="done"
        )]

        with patch("enhance.is_sensitive", return_value=False):
            result = enhance.process_single_item(
                chain, {"id": "1", "title": "A", "summary": "first"}, "Chinese"
            )

        self.assertEqual("ok", result["AI"]["tldr"])
        self.assertEqual(2, chain.invoke.call_count)
        sleep.assert_called_once_with(1)


    def test_auth_error_is_not_retried(self):
        chain = Mock()
        chain.invoke.side_effect = RuntimeError("HTTP 401: invalid api key")

        with patch("enhance.is_sensitive", return_value=False), \
                self.assertRaisesRegex(RuntimeError, "AI request failed for 1"):
            enhance.process_single_item(
                chain, {"id": "1", "title": "A", "summary": "first"}, "Chinese"
            )

        chain.invoke.assert_called_once()


class CheckpointTests(unittest.TestCase):
    @patch("enhance.build_chain")
    @patch("enhance.is_sensitive", return_value=False)
    def test_resume_reuses_completed_papers(self, sensitive, build):
        build.return_value.invoke.return_value = Structure(
            tldr="new", motivation="why", method="how", result="what", conclusion="done"
        )
        with TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "checkpoint.jsonl"
            existing = {
                "id": "1",
                "title": "A",
                "summary": "first",
                "AI": {
                    "tldr": "cached",
                    "motivation": "cached",
                    "method": "cached",
                    "result": "cached",
                    "conclusion": "cached",
                    "topics": [],
                },
            }
            checkpoint.write_text(json.dumps(existing) + "\n")
            result = enhance.process_all_items(
                [
                    {"id": "1", "title": "A", "summary": "first"},
                    {"id": "2", "title": "B", "summary": "second"},
                ],
                "test-model",
                "Chinese",
                1,
                checkpoint_file=str(checkpoint),
                checkpoint={"1": existing},
            )
            self.assertEqual("cached", result[0]["AI"]["tldr"])
            self.assertEqual("new", result[1]["AI"]["tldr"])
            build.return_value.invoke.assert_called_once()
            self.assertEqual(2, len(checkpoint.read_text().splitlines()))


@patch("enhance.is_sensitive", return_value=False)
class SinglePaperTests(unittest.TestCase):
    def test_sensitive_filter_is_called_once_for_generated_payload(self, sensitive):
        chain = Mock()
        chain.invoke.return_value = Structure(
            tldr="ok", motivation="why", method="how", result="what", conclusion="done"
        )
        result = enhance.process_single_item(
            chain, {"id": "1", "title": "A", "summary": "first"}, "Chinese"
        )
        self.assertIsNotNone(result)
        self.assertEqual(2, sensitive.call_count)
        self.assertIn("ok", sensitive.call_args_list[1].args[0])
        self.assertIn("done", sensitive.call_args_list[1].args[0])

    @patch("enhance.build_chain")
    def test_only_one_request_and_no_report_overwrite(self, build, sensitive):
        build.return_value.invoke.return_value = Structure(
            tldr="ok", motivation="why", method="how", result="what", conclusion="done"
        )
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "day.jsonl"
            source.write_text('{"id":"1","title":"A","summary":"first"}\n'
                              '{"id":"2","title":"B","summary":"second"}\n')
            report = Path(tmp) / "day_AI_enhanced_Chinese.jsonl"
            report.write_text("existing")
            with patch("sys.argv", ["enhance.py", "--data", str(source), "--test-one"]), \
                    patch.dict("os.environ", LANGUAGE="Chinese"):
                enhance.main()
            build.return_value.invoke.assert_called_once_with(
                {"language": "Chinese", "content": "标题：A\n\n摘要：first"}
            )
            self.assertEqual("existing", report.read_text())

    def test_no_placeholder_or_retry(self, sensitive):
        chain = Mock()
        chain.invoke.return_value = None
        with self.assertRaisesRegex(RuntimeError, "AI request failed"):
            enhance.process_single_item(chain, {"id": "1"}, "Chinese", test_one=True)
        chain.invoke.assert_called_once()
