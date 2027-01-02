from datetime import date
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import URLError

from prepare_daily import prepare


def paper(pid, *categories):
    return json.dumps(dict(id=pid, title="Test", summary="Abstract",
                           authors=["A"], categories=categories)) + "\n"


class PrepareDailyTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Path(tmp.name) / "store"
        self.output = Path(tmp.name) / "data"
        self.day = date(2026, 12, 29)
        self.name = f"{self.day}.jsonl"

    def run_prepare(self, test_one=True):
        prepare(self.day, {"cs.AI"}, self.store, self.output, test_one)
        return (self.output / self.name).read_text(encoding="utf-8")

    @patch("prepare_daily.download")
    def test_cache_full_input_and_reuse_before_network(self, download):
        first = paper("1", "cs.AI")
        second = paper("2", "cs.AI")
        download.return_value = first * 2 + paper("3", "cs.CV", "cs.AI") + second
        self.assertEqual(first + second, self.run_prepare())
        self.assertFalse((self.store / "data").exists())
        self.assertEqual(first + second, self.run_prepare(test_one=False))
        download.assert_called_once_with(self.name)

    @patch("prepare_daily.download")
    def test_use_own_archive(self, download):
        archive = self.store / "data"
        archive.mkdir(parents=True)
        (archive / self.name).write_text(paper("1", "cs.AI"), encoding="utf-8")
        self.assertEqual(paper("1", "cs.AI"), self.run_prepare())
        download.assert_not_called()

    @patch("prepare_daily.subprocess.run")
    @patch("prepare_daily.download", side_effect=URLError("offline"))
    def test_no_expensive_fallback_in_test_mode(self, download, crawl):
        with self.assertRaisesRegex(RuntimeError, "full crawl"):
            self.run_prepare()
        crawl.assert_not_called()

    @patch("prepare_daily.download")
    @patch("prepare_daily.subprocess.run")
    def test_backfill_requires_matching_archive(self, crawl, download):
        download.return_value = paper("1", "cs.CV")
        for test_one in (True, False):
            with self.assertRaisesRegex(RuntimeError, str(self.day)):
                prepare(self.day, {"cs.AI"}, self.store, self.output, test_one, archive_only=True)
        crawl.assert_not_called()
        self.assertFalse((self.output / self.name).exists())
        download.return_value = paper("2", "cs.AI")
        prepare(self.day, {"cs.AI"}, self.store, self.output, False, archive_only=True)
        download.assert_called_with(self.name)
        self.assertEqual(download.return_value, (self.output / self.name).read_text(encoding="utf-8"))

    @patch("prepare_daily.download")
    def test_test_one_reuses_latest_complete_cache(self, download):
        cache = self.store / "raw-cache"
        cache.mkdir(parents=True)
        (cache / "2026-12-28.jsonl").write_text(
            paper("old", "cs.AI"), encoding="utf-8"
        )

        self.assertEqual(paper("old", "cs.AI"), self.run_prepare())
        download.assert_called_once_with(self.name)

    @patch("prepare_daily.download", return_value="<html>not a paper</html>")
    def test_bad_upstream_falls_back_to_crawler(self, download):
        def crawl(args, **kwargs):
            Path(args[-1]).write_text(paper("1", "cs.AI"), encoding="utf-8")

        with patch("prepare_daily.subprocess.run", side_effect=crawl):
            self.assertEqual(paper("1", "cs.AI"), self.run_prepare(test_one=False))
