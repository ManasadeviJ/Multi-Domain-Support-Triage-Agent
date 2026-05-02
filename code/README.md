# Support Triage Agent — HackerRank Orchestrate 2026

A terminal-based, three-layer intelligent support triage agent that processes tickets across HackerRank, Claude, and Visa ecosystems using **only the provided corpus** (no external API calls for ground-truth answers).

## Architecture

```
Input ticket
    │
    ▼
┌─────────────────────────────┐
│  1. UNDERSTANDING LAYER     │  risk_engine.py
│  • Domain inference          │  • Detects company even when "None"
│  • Multi-intent detection    │  • Classifies primary product area
│  • Keyword + pattern signals │
└────────────┬────────────────┘
             │
    ▼
┌─────────────────────────────┐
│  2. SAFETY LAYER            │  risk_engine.py + agent.py
│  • Risk scoring (0–10+)     │  • FRAUD / FINANCIAL / LEGAL / SAFETY
│  • Jailbreak detection       │  • Prompt injection patterns
│  • Escalation gate          │  • Policy: no non-admin access restores
└────────────┬────────────────┘
             │
    ▼
┌─────────────────────────────┐
│  3. RETRIEVAL + RESPONSE    │  retriever.py + responder.py
│  • TF-IDF (bigram, 774 docs)│  • Domain-filtered retrieval
│  • Confidence scoring       │  • Grounded answer synthesis
│  • Structured output        │  • Step extraction from corpus
└─────────────────────────────┘
             │
    ▼
   output.csv
```

## Key Design Decisions

| Feature | Approach |
|---|---|
| Retrieval | TF-IDF with bigrams, domain-weighted cosine similarity |
| Domain inference | Keyword signal tables per domain (HackerRank / Claude / Visa) |
| Risk scoring | Additive multi-category scoring (FRAUD +3, FINANCIAL +2, LEGAL +2, SAFETY +3) |
| Jailbreak detection | Pattern matching for prompt injection, system reveal, malicious commands |
| Escalation policy | Risk score ≥ 6 (critical flags) + non-admin access requests |
| Multi-intent | Detected and logged; highest-risk area selected as primary |
| Confidence | Low-confidence + ambiguous domain → escalate safely |
| Response grounding | 100% from corpus; step extraction + paragraph synthesis |

## Files

```
code/
├── main.py         — Entry point: reads support_tickets.csv, writes output.csv
├── agent.py        — Orchestrator: wires understanding → safety → retrieval → response
├── retriever.py    — Corpus loader (774 docs) + TF-IDF retriever
├── risk_engine.py  — Risk scorer, domain inferrer, escalation decider
├── responder.py    — Grounded response builder
└── README.md       — This file
```

## Setup & Run

```bash
# 1. Install dependencies (Python 3.10+)
pip install scikit-learn numpy pandas

# 2. From repo root:
python code/main.py
```

No API keys required. All answers come from `data/`.

Output is written to `support_tickets/output.csv`.

## Dependencies

- `scikit-learn` — TF-IDF vectoriser, cosine similarity
- `numpy` — array operations
- `pandas` — CSV I/O (via stdlib csv)
- Python 3.10+ stdlib: `csv`, `re`, `pathlib`, `dataclasses`
