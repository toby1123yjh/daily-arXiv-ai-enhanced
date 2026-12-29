from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import enhance
from structure import Structure


@patch("enhance.is_sensitive", return_value=False)
class SinglePaperTests(unittest.TestCase):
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
                {"language": "Chinese", "content": "Title: A\n\nAbstract: first"}
            )
            self.assertEqual("existing", report.read_text())

    def test_no_placeholder_or_retry(self, sensitive):
        chain = Mock()
        chain.invoke.return_value = None
        with self.assertRaisesRegex(RuntimeError, "AI request failed"):
            enhance.process_single_item(chain, {"id": "1"}, "Chinese", test_one=True)
        chain.invoke.assert_called_once()
