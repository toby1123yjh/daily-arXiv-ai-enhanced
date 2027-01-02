"""Prepare a complete, reusable day's input before any paid AI calls."""

import argparse
import json
import os
from datetime import date
from pathlib import Path
import subprocess
import sys
from urllib.error import URLError
from urllib.request import urlopen


UPSTREAM = "https://raw.githubusercontent.com/dw-dengwei/daily-arXiv-ai-enhanced/data/data"


def _available_categories(papers):
    return {
        category
        for paper in papers
        for category in paper.get("categories", [])
    }


def select_papers(text, categories):
    papers = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        paper = json.loads(line)
        if not isinstance(paper, dict) or not isinstance(paper.get("categories"), list):
            raise ValueError("Invalid paper record")
        if not paper["categories"] or paper["categories"][0] not in categories:
            continue
        if not all(isinstance(paper.get(k), str) and paper[k].strip()
                   for k in ("id", "title", "summary")):
            raise ValueError("Missing paper ID, title or abstract")
        if not isinstance(paper.get("authors"), list):
            raise ValueError("Missing paper authors")
        papers.setdefault(paper["id"], paper)
    return list(papers.values())


def prepare(day, categories, store, output, test_one, *, archive_only=False):
    name = f"{day}.jsonl"
    cache = store / "raw-cache" / name
    output.mkdir(parents=True, exist_ok=True)
    target = output / name
    sources = [
        ("own cache", lambda: cache.read_text(encoding="utf-8")),
        ("own archive", lambda: (store / "data" / name).read_text(encoding="utf-8")),
        ("upstream", lambda: download(name)),
    ]
    for label, read in sources:
        try:
            papers = select_papers(read(), categories)
        except FileNotFoundError:
            continue
        except (URLError, TimeoutError, ValueError) as exc:
            print(f"Cannot use {label}: {exc}", file=sys.stderr)
            continue
        # A partial upstream category set must not silently narrow the daily crawl.
        if categories <= _available_categories(papers):
            break
        print(f"Incomplete categories in {label}; trying next source")
    else:
        if archive_only:
            raise RuntimeError(f"No complete archive for {day}; refusing to substitute another day.")
        if test_one:
            fallback = latest_complete_cache(store, categories, name)
            if fallback is None:
                raise RuntimeError("No complete cached input. Test mode will not start a full crawl.")
            label, papers = fallback
            print(f"Test mode: reusing {label}")
        else:
            label = "arXiv"
            subprocess.run(
                [sys.executable, "-m", "scrapy", "crawl", "arxiv", "-O", str(target.resolve())],
                cwd=Path(__file__).resolve().parent,
                env={**os.environ, "CATEGORIES": ",".join(sorted(categories))},
                check=True,
            )
            papers = select_papers(target.read_text(encoding="utf-8"), categories)

    print(f"{day}: {len(papers)} unique papers from {label}")
    raw = "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in papers)
    target.write_text(raw, encoding="utf-8")
    if papers and label != "own cache":
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(raw, encoding="utf-8")


def latest_complete_cache(store, categories, current_name):
    """Find the newest complete dated input for single-paper checks."""
    candidates = list((store / "raw-cache").glob("????-??-??.jsonl"))
    candidates += list((store / "data").glob("????-??-??.jsonl"))
    for path in sorted(candidates, key=lambda item: item.name, reverse=True):
        if path.name == current_name:
            continue
        try:
            papers = select_papers(path.read_text(encoding="utf-8"), categories)
        except (FileNotFoundError, ValueError):
            continue
        if categories <= _available_categories(papers):
            return f"cached input {path.name}", papers
    return None


def download(name):
    with urlopen(f"{UPSTREAM}/{name}", timeout=30) as response:
        return response.read().decode("utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", type=date.fromisoformat, required=True)
    parser.add_argument("--test-one", action="store_true")
    parser.add_argument("--archive-only", action="store_true")
    args = parser.parse_args()
    selected = {s.strip() for s in os.environ["CATEGORIES"].split(",") if s.strip()}
    if not selected:
        parser.error("CATEGORIES cannot be empty")
    prepare(args.date, selected, Path("store"), Path("data"), args.test_one,
            archive_only=args.archive_only)
