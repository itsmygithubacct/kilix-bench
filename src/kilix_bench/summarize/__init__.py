"""Kilix Summarize: a summarization quality suite with fixed-pattern scoring."""
import json
from pathlib import Path

SUITE_FILE = Path(__file__).with_name("suite.json")


def load_suite(path=SUITE_FILE):
    return json.loads(Path(path).read_text())


def prompt(suite, item):
    return (suite["instruction"].format(budget=item["budget"])
            + "\n\n--- BEGIN DOCUMENT ---\n" + item["source"].rstrip("\n") + "\n--- END DOCUMENT ---\n")
