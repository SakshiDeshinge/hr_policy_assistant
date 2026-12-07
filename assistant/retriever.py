"""BM25 + abbreviation-expanded retriever for handbook sections."""
from __future__ import annotations

import math
import re
from collections import Counter

from .parser import SectionChunk

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "do", "does", "did", "can", "could",
    "would", "should", "will", "shall", "may", "might", "i", "my", "me", "we", "our",
    "you", "your", "he", "she", "it", "they", "them", "their", "in", "on", "at", "to",
    "for", "of", "with", "by", "from", "as", "if", "or", "and", "but", "not", "no",
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how", "get", "got",
    "have", "has", "had", "be", "been", "being", "this", "that", "these", "those", "there",
    "company", "tarangini", "softworks", "handbook", "policy", "policies", "rule", "rules",
}

SYNONYMS = {
    "wfh": ["work", "home", "remote", "hybrid"],
    "remote": ["work", "home", "hybrid"],
    "resign": ["notice", "period", "leaving"],
    "resignation": ["notice", "period", "leaving"],
    "quit": ["notice", "period", "leaving"],
    "pay": ["salary", "payroll", "allowance", "reimbursement"],
    "flight": ["travel", "class", "domestic", "international"],
    "train": ["travel", "class", "domestic"],
    "cab": ["local", "travel", "vehicle", "taxi"],
    "taxi": ["local", "travel", "vehicle"],
    "laptop": ["laptop", "device", "equipment"],
    "macbook": ["laptop", "device"],
    "doctor": ["health", "insurance", "check-up", "medical"],
    "hospital": ["health", "insurance"],
    "parents": ["parents", "cover", "insurance"],
    "kids": ["maternity", "paternity", "children", "dependent"],
    "child": ["maternity", "paternity", "children", "dependent"],
    "baby": ["maternity", "paternity"],
    "marriage": ["marriage", "wedding"],
    "wedding": ["marriage"],
    "death": ["bereavement"],
    "funeral": ["bereavement"],
}


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens with lightweight singularization."""
    raw = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", text.lower())
    tokens: list[str] = []
    for tok in raw:
        if tok in STOPWORDS or len(tok) < 2:
            continue
        if tok.endswith("ies") and len(tok) > 4:
            tok = tok[:-3] + "y"
        elif tok.endswith("s") and not tok.endswith("ss") and len(tok) > 3:
            tok = tok[:-1]
        tokens.append(tok)
    return tokens


def expand_query_tokens(question: str, abbreviations: dict[str, str]) -> list[str]:
    """Tokenize question and expand Appendix B acronyms and common HR synonyms."""
    raw_words = re.findall(r"[a-z0-9&]+", question.lower())
    expanded_phrases = [question]
    for w in raw_words:
        if w in abbreviations:
            expanded_phrases.append(abbreviations[w])
        if w in SYNONYMS:
            expanded_phrases.extend(SYNONYMS[w])
    return tokenize(" ".join(expanded_phrases))


class HandbookRetriever:
    """In-memory BM25 index over active (non-superseded) handbook sections."""

    def __init__(self, sections: list[SectionChunk], abbreviations: dict[str, str], k1: float = 1.5, b: float = 0.75):
        # Exclude Appendix A superseded sections so old policies are never served as current rules
        self.sections = [s for s in sections if not s.is_superseded]
        self.abbreviations = abbreviations
        self.k1 = k1
        self.b = b

        self.doc_tokens: list[list[str]] = []
        self.title_tokens: list[set[str]] = []
        self.doc_freqs: Counter[str] = Counter()

        for sec in self.sections:
            # Weight section title and chapter title into the indexed document
            combined = f"{sec.section_title} {sec.section_title} {sec.chapter_title} {sec.content}"
            toks = tokenize(combined)
            self.doc_tokens.append(toks)
            self.title_tokens.append(set(tokenize(sec.section_title)))
            for t in set(toks):
                self.doc_freqs[t] += 1

        self.num_docs = len(self.sections)
        self.avg_dl = sum(len(d) for d in self.doc_tokens) / max(self.num_docs, 1)

    def _idf(self, term: str) -> float:
        df = self.doc_freqs.get(term, 0)
        return math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))

    def search(self, question: str, top_k: int = 4) -> list[tuple[SectionChunk, float]]:
        """Return top_k (SectionChunk, score) pairs sorted by descending relevance."""
        q_tokens = expand_query_tokens(question, self.abbreviations)
        if not q_tokens:
            return []

        q_unique = set(q_tokens)
        scored: list[tuple[SectionChunk, float]] = []

        for idx, sec in enumerate(self.sections):
            doc = self.doc_tokens[idx]
            if not doc:
                continue
            tf_map = Counter(doc)
            dl = len(doc)
            score = 0.0
            for term in q_tokens:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf(term)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                score += idf * ((tf * (self.k1 + 1.0)) / denom)

            # Bonus when query terms directly match the section heading
            title_hits = len(q_unique & self.title_tokens[idx])
            if title_hits:
                score += 1.5 * title_hits

            if score > 0:
                scored.append((sec, score))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]
