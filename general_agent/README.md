> This is the general version, developed only on Train and synthetic data (this family of versions reached a public score of 0.436). The submitted solution is in `../submitted_solution/`.

# Municipal question answering with one small open model

Pipeline for the GenAI for Good Challenge (Cities Edition, Phase 1). One generative model with fewer than 3 billion
parameters writes short analysis programs over the supplied files, reads the executed results and writes the answer.
Everything else is deterministic code or non-generative models (text embeddings, a cross-encoder, OCR).

The code contains no question IDs, no Source_IDs of the Test set, no Test file names, no stored answers and no rules written
for single questions. `tests/check_clean.py` scans the code for copied Test material.

## Model

| Item | Value |
|---|---|
| Generative model | MiniCPM5-2B (openbmb), 2,516,756,480 parameters, Apache-2.0, text only |
| Weights | `hf.co/openbmb/MiniCPM5-2B-GGUF:Q8_0` served by Ollama (llama.cpp) |
| Limits per question | at most 15 calls and 12,000 generated tokens, enforced in `llm.py` (`Budget`); thinking, retries and self-checks are counted |
| Embeddings | `intfloat/multilingual-e5-small` (MIT, sentence encoder, not generative) |
| Re-ranking | `BAAI/bge-reranker-v2-m3` (Apache-2.0, cross-encoder, not generative) |
| OCR of scanned images | RapidOCR (ONNX detector and CRNN recogniser, Apache-2.0, not generative) |

No model was trained or fine-tuned. Test questions and sources are only used for inference.

## How a question is answered

1. **Readers** (`readers.py`, `workspace.py`): every source becomes a typed Python object chosen by file format only: tables, map
   layers, workbooks with labelled cells (multi-level headers, status markers, stored and displayed values), PDF/HTML/Markdown
   documents with tables, rasters, LAS/LAZ point clouds, CityJSON, IFC, SQLite and property graphs, GTFS, NeTEx, scanned images.
   Tables with coordinates also get a point layer, nested lists a child table. Look-ups record the cell, page or line they read.
   Examples of the calculators: zone statistics of measured rasters (`stats`), class areas (`counts`), points inside a footprint
   (`inside`), graph edges with the labels and names of both end nodes (`edges`, `pairs`), workbook rows, columns and whole tables
   by their labels (`row`, `col`, `get`), storey elevations in metres (IFC).
2. **Description** (`describe.py`): schema cards, column definitions and code lists found in data dictionaries, columns that link
   tables, worksheets and cells whose labels share words with the question, usage examples with the real names of the case, guide
   texts, and passages from the documents (`retrieval.py`: BM25 + embeddings, re-ordered by the cross-encoder; passages that
   repeat one already chosen are skipped; PDF ligatures are spelled out).
3. **Facts** (`facts.py`): the general calculators are applied to the entities that the question names and that exist in the data
   (dates, routes, stops, graph labels, features, rooms, buildings, classes, values). The results are listed as facts.
4. **Item selection** (`agent.select_items`, model call): for cases with many tables or sheets the model picks the ones it needs.
5. **Analysis** (`agent.solve`, model calls): the model writes Python over the loaded variables. It runs in a child process
   (`worker.py`, `executor.py`). Errors, filters that match nothing (with the closest existing values), shares outside 0-100%,
   degrees used as metres, blank operands, joins that match almost nothing, question words whose data value the program does not
   use, and similar signs of mistakes are sent back for correction. A missing column or key is reported with the similar names
   that exist, and with the column where that name occurs as a value; a missing attribute with what the object really is (one
   shape instead of a layer, a table that lost its geometry) and which loaded objects do have it. A few unambiguous slips are repaired and reported instead (a map
   layer compared row by row with another layer, times with minutes joined to hourly records). The model then says DONE or extends
   the program.
6. **Decisions** (`agent.verdicts`, model calls): each yes/no part is decided with a short reasoning step before the answer is written.
7. **Answer** (`agent.write`, model call): the final text. Codes printed by the program are given with their names from the lookup
   tables of the case. Numbers that occur neither in the program output nor in the texts trigger one rewrite.
8. **Evidence** (`agent.evidence`): built from the recorded look-ups, the columns used by the program and the matching sentences of
   the documents.

## Reproduce

Requirements: Python 3.12, Ollama 0.40 or newer, about 6 GB of GPU memory (RTX 4090: far more than needed).

```bash
pip install -r requirements.txt
ollama pull hf.co/openbmb/MiniCPM5-2B-GGUF:Q8_0
OLLAMA_NUM_PARALLEL=4 OLLAMA_CONTEXT_LENGTH=24576 ollama serve &
```

The challenge files (`Test.csv`, `SourceManifest.csv`, `SampleSubmission.md`, `Sources/`) stay in the parent folder of this one
(or set `MQA_ROOT`). One command answers all questions and writes the submission file:

```bash
bash reproduce.sh            # 3 parallel workers; resumable; writes ../submissions/sub_clean.md and validates it
```

Useful settings (defaults in brackets): `MQA_OLLAMA_URL` (http://127.0.0.1:11434), `MQA_SEED` (42), `MQA_ENC_DEVICE` (cpu; `cuda`
speeds up retrieval), `MQA_ROUNDS` (6), `MQA_ATTEMPTS` (see `reproduce.sh`). Greedy decoding and fixed seeds are used; small
differences between GPU back ends remain possible.

## Development data

Only these were used to develop and measure the pipeline:

* the nine Train questions and 27 further questions written on the Train sources (`devhard.py`);
* five synthetic suites with fictional cities in the same file formats (`tests/make_synth.py` ... `tests/make_synth5.py`), whose
  expected values follow from how the data was generated. Suite 5 holds long PDF/HTML reports with look-alike tables (other
  years, superseded figures, other units), footnotes and method notes.

`score_dev.py` checks required numbers, names and yes/no verdicts in the answers. No external data is used.

## Files

| File | Purpose |
|---|---|
| `run.py` | batch runner (shards, resume, submission file) |
| `agent.py` | prompts, code/verdict/answer steps, evidence |
| `llm.py` | model client with the call and token budget |
| `worker.py`, `executor.py` | sandboxed execution of the analysis programs |
| `workspace.py`, `readers.py`, `common.py` | file readers and calculators |
| `describe.py`, `facts.py`, `retrieval.py` | deterministic case description, facts, passages |
| `submission.py`, `validate.py` | output format |
| `tests/` | contamination scan and synthetic suites |
