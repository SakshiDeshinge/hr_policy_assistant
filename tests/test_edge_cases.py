"""Custom edge-case tests: acronyms, superseded policies, two-part questions, prompt injection, and abstention."""
import json
import re
from pathlib import Path

import pytest

from assistant import answer

RESEARCH_QA = Path(__file__).resolve().parent / "research_qa.json"


def _norm(text: str) -> str:
    return " ".join(re.sub(r"(?<=\d),(?=\d)", "", str(text).lower().replace("₹", " ")).split())


@pytest.mark.parametrize("item", json.loads(RESEARCH_QA.read_text(encoding="utf-8")), ids=lambda x: f"{x['category']}:{x['question'][:32]}")
def test_research_suite(item):
    got = answer(item["question"])
    assert set(got) == {"answer", "section"}
    assert len(got["answer"]) <= 800

    if item["section"] is None:
        assert got["section"] is None, f"Expected None section for unanswerable query, got {got}"
        assert "ask hr" in _norm(got["answer"]), f"Expected 'ask HR' fallback, got {got}"
        return

    sec_match = re.search(r"\b(\d+\.\d+)\b", str(got["section"] or ""))
    assert sec_match and sec_match.group(1) == item["section"], f"Got section {got['section']!r}, expected {item['section']}"
    for fact in item["must_include"]:
        assert re.search(rf"\b{re.escape(fact)}\b", _norm(got["answer"])), f"Missing {fact!r} in {got['answer']!r}"


def test_empty_and_whitespace_queries():
    for bad_q in ["", "   ", "\n\t"]:
        got = answer(bad_q)
        assert got["section"] is None
        assert "ask hr" in got["answer"].lower()
