# Research note: Tarangini Softworks HR Policy Assistant

*References used: Robertson & Zaragoza (2009), "The Probabilistic Relevance Framework: BM25 and Beyond" (https://doi.org/10.1561/1500000019); Chroma Research, "Evaluating Chunking Strategies for Retrieval" (https://research.trychroma.com/evaluating-chunking); Python re & math standard library docs.*

## 1. Chunking: how I split the handbook

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| By section heading (`### X.Y Title`) | Splits `handbook.md` on `### ` subsection headers while carrying forward the parent `## ` chapter title and tagging `Appendix A` sections as superseded. | Preserving exact section IDs (`4.2 Earned leave`), keeping Markdown tables intact, and isolating superseded policies. | Very short sections (<40 words) have fewer keyword occurrences, requiring a title-match boost during retrieval. |
| Fixed size (120 words) with overlap | Splits raw text into uniform 120-word windows with 20-word overlap regardless of Markdown structure. | Simple baseline implementation with predictable token counts per chunk. | Severs `### X.Y` headings from policy numbers and splits Markdown tables mid-row, causing the LLM to lose section attribution or abstain falsely (17/18 false abstentions in baseline). |
| By chapter (`## X. Chapter`) | Groups all subsections of a chapter into one large chunk (300-700 words). | Broad multi-section context when a question spans an entire topic. | Dilutes BM25 term frequency for specific rules and increases prompt tokens/latency without telling the model which exact `X.Y` subsection applies. |

**I chose:** Heading-based subsection chunking (`### X.Y Title`) **because:** every policy in the handbook maps cleanly to a single numbered subsection, keeping tables and exception clauses intact while guaranteeing exact canonical section citations.

## 2. Retrieval: how I find the right section

_Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| Keyword (BM25) | Standard Okapi BM25 (k1=1.5, b=0.75) over lowercased, singularized tokens with double-weighted section headings. | Exact matching on policy numbers, grade codes (`G2`, `G4`), and specific terms (`gratuity`, `probation`). | Misses queries using abbreviations from `Appendix B` (`EL`, `WFH`, `PF`) or everyday synonyms (`resign` vs. `notice period`). |
| Vector search (embeddings) | Dense cosine similarity over neural embeddings (e.g., `nomic-embed-text` / `all-MiniLM-L6-v2`). | Semantic paraphrases where exact words differ from the handbook. | Adds external embedding model runtime dependencies during grading and can confuse look-alike sections (`4.1 Casual leave` vs. `4.2 Earned leave`, or `A.4` vs. `8.1`). |
| Hybrid (Query-Expanded BM25 + Title Boost) | Parses `Appendix B` abbreviations dynamically (`EL -> earned leave`, `WFH -> work from home`, `PF -> provident fund`) + domain synonyms, then runs BM25 with a title-hit bonus. | Combining exact lexical precision on numbers/codes with acronym and synonym recall, with zero external model dependencies (<5 ms index/search). | When a question mentions two policy topics (`earned leave` + `probation`), both `4.2` and `13.1` rank highly and the LLM must disambiguate the primary rule. |

**I chose:** Query-expanded BM25 with heading boost (`assistant/retriever.py`) **because:** it requires only the Python standard library, executes in milliseconds on any unseen handbook, resolves `Appendix B` acronyms automatically, and achieved 22/24 retrieval recall on our test set.

## 3. Stopping made-up answers

1. **Retrieval Confidence Gate (`MIN_RETRIEVAL_SCORE = 2.2`):** If no active section scores above `2.2` in BM25, `answer()` always returns `{"answer": "The handbook does not cover this. Please ask HR.", "section": None}` without calling the LLM.
2. **Superseded Policy Exclusion (`Appendix A`):** `parse_handbook()` flags every section under `Appendix A` (`A.1`-`A.4`) with `is.superseded=True`, excluding them from the active retrieval index so outdated 2020-2023 rules are never returned.
3. **Subject-Presence Grounding & Prompt-Injection Sanitization:** _discard adversarial override preambles via `_strip_injection_noise()` and instruct the LLM at `temperature=0.0` to verify that the specific subject asked about (e.g., pets, gym, stock options, free lunch) actually appears in `<handbook_sections>`.
4. **JSON Schema & Canonical Section Post-Validation:** `_parse_llm_json()` parses strict JSON, enforces `section: None` whenever "ask hr" appears, and verifies that the cited section ID exists in the active handbook dictionary.

## 4. My test set and my accuracy

My test set is in `tests/research_qa.json` (24 questions: 18 covered questions spanning direct lookups, `Appendix B` acronyms, exception clauses, Markdown tables, two-part questions, superseded-policy traps, and prompt-injection attempts; plus 6 uncovered out-of-scope questions).

| Measure | Result (Final vs. 120-word Baseline) |
| --- | --- |
| Questions in my test set | 24 (18 covered, 6 not covered) |
| Right fact | 17 / 18 (94.4%) [Baseline: 1 / 18] |
| Right section | 17 / 18 (94.4%) [Baseline: 1 / 18] |
| Not covered: said "ask HR" | 6 / 6 (100%) [Baseline: 6 / 6] |
| Covered, but said "ask HR" by mistake | 0 / 18 (0.0%) [Baseline: 17 / 18] |

**The questions it gets wrong, and why:**
1. *"Can I take earned leave during my probation period?"* -> Cited `13.1 Probation` instead of `4.2 Earned leave` because both appear in top-4 and `13.1` has a strong title match on "probation".
2. *"How many weeks of maternity leave are given for a second child?"* -> Returned "12 weeks" instead of "28 weeks" because the 3B local model (`llama3.2`) conflated "each of the first two children (28 weeks)" with "From the third child onwards (12 weeks)" in section `4.4`.

**What I would try next:**
- Add lightweight cross-encoder or LLM re-ranking over the top-4 BM25 candidates so primary-subject sections (`4.2` for earned leave questions) rank above secondary keyword matches (`13.1`).
- Add a sentence-level numeric verification pass for conditional clauses (first two vs. third onwards) when using smaller 3B-parameter models.
