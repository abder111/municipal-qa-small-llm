# Municipal question answering with one small open model

My solution to the technical assessment of the [GenAI for Good Challenge: Cities Edition](https://zindi.world/competitions/GenAI-for-Good-Challenge) (IEEE Humanitarian Technologies and UNDP, on Zindi, 2026).

**In one line:** answer planning questions about transport, energy and green spaces from raw city files, letting code compute every number and a model under 3 billion parameters write the sentence.

| | |
|---|---|
| Task | 600 questions, each answered with cited evidence |
| Metric | LLM judge: 0.8 correctness + 0.2 evidence |
| Result | public score **0.9086**, provisional rank **#86** on the private leaderboard |
| Limits | one generative model up to 3 B parameters, 15 calls and 12,000 generated tokens per question |
| Stack | Python 3.12, Ollama (`qwen3.5:2b`), GeoPandas, Rasterio, PyMuPDF, RapidOCR, BM25 |

## The problem

City teams have the information they need, but it is scattered over timetables, maps, spreadsheets, building models and PDF reports. A question such as "which entrance is closest to this platform, and is it step-free?" needs several files, some geometry and proof of where the answer comes from.

Small models are bad at arithmetic and at reading large files. The design follows from that: **the model never computes a number**.

## Pipeline of the submitted solution

```mermaid
flowchart TD
    Q[Question, context<br/>and source IDs] --> R[Typed readers<br/>GTFS, NeTEx, GeoJSON, rasters, LAZ,<br/>CityJSON, IFC, SQLite graphs, PDF, scans]
    R --> S{Which reader fits?}
    S -->|known question family| T[Deterministic solver<br/>575 questions]
    S -->|research article| U[BM25 passages + 1 model call<br/>7 questions]
    S -->|scanned map sheet| V[OCR crops read by the model<br/>15 questions]
    S -->|no match| W[Tool-calling agent<br/>3 questions]
    T --> X[Draft answer<br/>and evidence lines]
    X --> Y[Small model rewrites the draft]
    Y --> Z{Same numbers, IDs,<br/>yes/no and negations?}
    Z -->|yes| O[Final answer]
    Z -->|no| X2[Keep the computed draft] --> O
    U --> O
    V --> O
    W --> O
```

Each evidence line has the form `SOURCE_ID | locator | claim` and points to a row, cell, page, feature or pixel region.

## Two solutions, and what the gap between them shows

| Version | Idea | Public score |
|---|---|---|
| Agent only (v9a) | the model plans with tools | 0.371 |
| General version, developed only on Train and synthetic data | family of `general_agent/` | 0.436 |
| **Solvers + small model (v11b, submitted)** | about 780 functions for the question families | **0.909** |

The submitted solvers were written after reading the wording of the test questions, which the organisers allowed in a public clarification as long as no answer is stored and no test ID is used. Every value is computed from the files at run time. The consequence is worth stating: **0.909 measures coverage of these question types, not general ability.** On questions with new wording, the system falls back to the agent, which is much weaker.

`general_agent/` is my attempt at the general version. The model writes short analysis programs, they run in a sandbox, and warning signs (empty filters, shares above 100%, degrees used as metres) are sent back for correction.

## Cost per question (submitted version)

| | Mean | Maximum | Limit |
|---|---|---|---|
| Model calls | 1.08 | 8 | 15 |
| Generated tokens | 85 | 1,174 | 12,000 |
| Time on a MacBook Pro M1 Pro | 2.3 s | 63 s | |

## Run

The challenge files (`Train.csv`, `Test.csv`, `SourceManifest.csv`, `SampleSubmission.md` and the extracted `sources/`) go in the root of the repository. They are not included.

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r submitted_solution/requirements.txt
ollama pull qwen3.5:2b
cd submitted_solution
MQA_INDEX=v3 ../.venv/bin/python -I build_index.py
MQA_INDEX=v3 MQA_SOLVERS=1 ../.venv/bin/python -I run.py --split test --run v11 --agent v2 --style safe --out ../submissions/sub_v11.md
../.venv/bin/python -I validate.py ../submissions/sub_v11.md v11
```

In the submitted file, the 3 agent answers came from an earlier frozen copy of the agent (v9), which is not included here.

## Repository

| Path | Content |
|---|---|
| `submitted_solution/solvers.py` | question families and their calculators |
| `submitted_solution/toolkit.py`, `helpers.py` | file readers and geometry |
| `submitted_solution/mapreader.py` | scanned map sheets |
| `submitted_solution/agent2.py` | tool-calling agent, rewrite step and its guard |
| `submitted_solution/llm.py`, `worker.py`, `validate.py` | call budget, sandbox, format checks |
| `general_agent/` | the general version, with its own README and synthetic test suites |
