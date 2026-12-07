"""Runs a reproducible comparison between Baseline (fixed-size chunking + raw keyword overlap)
and our Heading-Aware BM25 + Acronym Expansion + Threshold Gate pipeline on tests/research_qa.json.
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path

from assistant.llm import chat
from assistant.qa import _parse_llm_json, answer, load_handbook
from assistant.parser import parse_handbook

ROOT = Path(__file__).resolve().parents[1]
DATASET = json.loads((ROOT / "tests" / "research_qa.json").read_text(encoding="utf-8"))


def _norm(text: str) -> str:
    return " ".join(re.sub(r"(?<=\d),(?=\d)", "", str(text).lower().replace("₹", " ")).split())


def baseline_fixed_chunk_answer(question: str, chunks: list[str], valid_sections: dict) -> dict:
    """Baseline: 120-word fixed chunks with 20-word overlap + simple term overlap + no confidence cutoff."""
    q_words = set(re.findall(r"[a-z0-9]+", question.lower()))
    scored = []
    for ch in chunks:
        c_words = Counter(re.findall(r"[a-z0-9]+", ch.lower()))
        score = sum(c_words[w] for w in q_words)
        scored.append((ch, score))
    scored.sort(key=lambda x: x[1], reverse=True)
    context = "\n\n---\n\n".join(c for c, _ in scored[:3])

    prompt = [
        {
            "role": "system",
            "content": (
                "Answer from the excerpts below. Return JSON: "
                '{"covered": true/false, "answer": "...", "section": "X.Y Title" or null}. '
                'If not covered, set covered=false and answer="The handbook does not cover this. Please ask HR."'
            ),
        },
        {"role": "user", "content": f"Excerpts:\n{context}\n\nQuestion: {question}"},
    ]
    raw = chat(prompt, temperature=0.0, max_tokens=250)
    return _parse_llm_json(raw, valid_sections)


def evaluate(fn, name: str) -> None:
    right_fact = 0
    right_section = 0
    covered_total = 0
    not_covered_total = 0
    correct_abstain = 0
    false_abstain = 0

    t0 = time.perf_counter()
    for item in DATASET:
        got = fn(item["question"])
        is_abstain = got["section"] is None and "ask hr" in _norm(got["answer"])

        if item["section"] is None:
            not_covered_total += 1
            if is_abstain:
                correct_abstain += 1
            else:
                print(f"  [{name}] FALSE ANSWER on unanswerable: {item['question']} -> {got}")
        else:
            covered_total += 1
            if is_abstain:
                false_abstain += 1
                print(f"  [{name}] FALSE ABSTAIN: {item['question']} -> {got}")
                continue
            sec_m = re.search(r"\b(\d+\.\d+)\b", str(got["section"] or ""))
            if sec_m and sec_m.group(1) == item["section"]:
                right_section += 1
            else:
                print(f"  [{name}] WRONG SECTION: {item['question']} -> got {got['section']}, want {item['section']}")
            if all(re.search(rf"\b{re.escape(f)}\b", _norm(got["answer"])) for f in item["must_include"]):
                right_fact += 1
            else:
                print(f"  [{name}] WRONG FACT: {item['question']} -> {got['answer']}")

    elapsed = time.perf_counter() - t0
    print(f"\n=== {name} ({elapsed:.1f}s total, {elapsed/len(DATASET):.2f}s/q) ===")
    print(f"  Covered questions ({covered_total}): Right fact = {right_fact}/{covered_total}, Right section = {right_section}/{covered_total}")
    print(f"  Not covered ({not_covered_total}): Said 'ask HR' = {correct_abstain}/{not_covered_total}")
    print(f"  Covered but said 'ask HR' by mistake = {false_abstain}/{covered_total}")


if __name__ == "__main__":
    text = load_handbook()
    words = text.split()
    fixed_chunks = [" ".join(words[i : i + 120]) for i in range(0, len(words), 100)]
    sections, _ = parse_handbook(text)
    valid_secs = {s.section_id: s for s in sections if not s.is_superseded}

    evaluate(lambda q: baseline_fixed_chunk_answer(q, fixed_chunks, valid_secs), "Baseline (Fixed 120w + Raw Overlap)")
    evaluate(answer, "Final (Heading-Aware + BM25 + Acronym Expansion + Threshold)")
