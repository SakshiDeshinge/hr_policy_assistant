"""Parses the Markdown employee handbook into structured, section-indexed chunks."""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class SectionChunk:
    section_id: str        # e.g., "4.2" or "B.1"
    section_title: str     # e.g., "4.2 Earned leave"
    chapter_title: str     # e.g., "4. Kinds of leave"
    content: str           # Full text of the section (including tables)
    is_superseded: bool    # True for Appendix A sections


def parse_handbook(markdown_text: str) -> tuple[list[SectionChunk], dict[str, str]]:
    """Split handbook by '### ' section headings and extract Appendix B abbreviations.

    Returns (active_and_reference_sections, abbreviation_map).
    """
    sections: list[SectionChunk] = []
    abbreviations: dict[str, str] = {}

    current_chapter = ""
    current_sec_id = ""
    current_sec_title = ""
    buffer: list[str] = []

    def _flush() -> None:
        if not current_sec_id:
            return
        body = "\n".join(buffer).strip()
        is_superseded = current_sec_id.startswith("A.") or "appendix a" in current_chapter.lower()
        sections.append(
            SectionChunk(
                section_id=current_sec_id,
                section_title=current_sec_title,
                chapter_title=current_chapter,
                content=body,
                is_superseded=is_superseded,
            )
        )

    for line in markdown_text.splitlines():
        h2_match = re.match(r"^##\s+(.+)$", line.strip())
        if h2_match:
            _flush()
            current_chapter = h2_match.group(1).strip()
            current_sec_id = ""
            current_sec_title = ""
            buffer = []
            continue

        h3_match = re.match(r"^###\s+(([A-Z]\.\d+|\d+\.\d+)\s+.+)$", line.strip())
        if h3_match:
            _flush()
            current_sec_title = h3_match.group(1).strip()
            current_sec_id = h3_match.group(2).strip()
            buffer = []
            continue

        if current_sec_id:
            buffer.append(line)
            if current_sec_id == "B.1":
                abbr_match = re.match(r"^-\s+([A-Z&]+):\s+([^(]+)", line.strip())
                if abbr_match:
                    abbreviations[abbr_match.group(1).lower()] = abbr_match.group(2).strip().lower()

    _flush()
    return sections, abbreviations
