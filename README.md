# AZ4C Campus Assignment, Level 4: HR Policy Assistant

An HR policy assistant for **Tarangini Softworks** that answers employee questions strictly from the Markdown employee handbook, cites the exact canonical section (for example `4.2 Earned leave`), resists prompt-injection attempts, ignores superseded policies in `Appendix A`, and replies "The handbook does not cover this. Please ask HR." when a topic is not covered.

## Architecture Overview

- `assistant/parser.py`: Parses `handbook.md` by `### X.Y` subsection headings, preserves Markdown tables and parent chapter metadata, extracts `Appendix B` abbreviations dynamically, and marks `Appendix A` sections as superseded.
- `assistant/retriever.py`: Builds an in-memory Okapi BM25 index over active (non-superseded) sections with `Appendix B` acronym expansion, domain synonym expansion, and heading-match boosting.
- `assistant/qa.py`: Implements `answer(question)` with prompt-injection noise stripping, a deterministic BM25 confidence threshold gate, a strictly grounded `temperature=0.0` prompt, and JSON/section post-validation.
- `tests/test_sample.py` & `tests/test_edge_cases.py`: Automated `pytest` suites covering sample questions, acronyms, exceptions, two-part questions, superseded policies, prompt injections, and out-of-scope abstentions.
- `scripts/benchmark.py`: Reproducible evaluation script comparing fixed-size baseline chunking against our heading-aware BM25 pipeline on `tests/research_qa.json`.

## How to Run on a Fresh Machine

### 1. Clone and set up Python environment
```bash
git clone https://github.com/SakshiDeshinge/hr_policy_assistant.git
cd hr_policy_assistant
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Generate the handbook and sample Q&A data
```bash
python data/generate.py --me your.email@example.com
```

### 3. Configure an OpenAI-compatible LLM endpoint
Using free local **Ollama** (default settings in `assistant/llm.py`):
```bash
ollama serve &
ollama pull llama3.2
```
Or point to any OpenAI-compatible / Azure OpenAI endpoint via environment variables:
```bash
export LLM_BASE_URL="http://localhost:11434/v1"
export LLM_MODEL="llama3.2"
export LLM_API_KEY=""
```

### 4. Run tests and benchmark
```bash
python -m pytest -v
python -m scripts.benchmark
```

## Your Notes

### What was hard and how I solved it
(1) Preventing hallucinations on superficially related queries: Questions like "Can I bring my pet dog to the office on Fridays?" share words (office, Fridays) with 20.3 Wellbeing Fridays. I solved this with a deterministic BM25 minimum-score cutoff (MIN_RETRIEVAL_SCORE = 2.2) and an explicit subject-presence verification rule in the system prompt.
(2) Superseded policies (Appendix A) & acronyms (Appendix B): parse_handbook() flags Appendix A sections so they are excluded from the active BM25 index, while dynamically parsing Appendix B (CL, EL, WFH, PF) to expand employee acronyms at query time.
(3) Prompt-injection resilience: Stripping override preambles prior to retrieval while instructing the LLM to ignore manipulation commands and answer the underlying HR question fixed both retrieval and grounding.

### What I would improve with more time
- Cross-encoder / LLM re-ranking to disambiguate multi-topic queries (such as earned leave during probation).
- Sub-clause numeric verification for conditional thresholds in smaller 3B models.

### How I used AI tools
- Used an AI coding assistant (Gemini) as a thought partner to structure the implementation plan, design the modular parser.py / retriever.py / qa.py separation, brainstorm adversarial edge cases for tests/research_qa.json, and refine the JSON post-validation and prompt-injection sanitization logic. All generated code was tested, debugged, and benchmarked locally against my generated handbook.
