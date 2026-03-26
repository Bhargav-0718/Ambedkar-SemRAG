# Ambedkar-SemRAG

**Semantically enhanced retrieval for Dr. Ambedkar’s English writings and related political–academic corpora.**

Public repository: [github.com/Bhargav-0718/Ambedkar-SemRAG](https://github.com/Bhargav-0718/Ambedkar-SemRAG)

---

## Abstract (project summary)

This codebase implements an end-to-end **Retrieval-Augmented Generation (RAG)** stack that follows the **SemRAG** idea: build **semantic chunks** from long PDFs, construct a **knowledge graph** with **community structure**, and run **hybrid retrieval** that combines **local** (entity- and chunk-centric) search with **global** (community-summary) search. The system targets high-quality grounding on dense book-length material (e.g. collected works), with validation steps to guard against silent text loss during chunking.

The companion **paper draft** (`Paper_Draft_1.pdf`) develops the methodology, evaluation, and corpus framing; this README summarizes the **software** side for reproducibility. If you use the draft formally, cite it once it is publicly available (preprint or proceedings); until then, cite this repository and the SemRAG reference below.

---

## Relation to SemRAG

The implementation is aligned with the **SemRAG: Semantically-Enhanced Retrieval-Augmented Generation** architecture described in:

- Li, Z. et al., *SemRAG: Semantically-Enhanced Retrieval-Augmented Generation*, arXiv:2507.21110 — [https://arxiv.org/abs/2507.21110](https://arxiv.org/abs/2507.21110)

Ambedkar-SemRAG instantiates that blueprint for **English PDF ingestion**, **embedding-based semantic chunking** (with configurable similarity thresholds and sentence buffers, consistent with the paper’s grouping logic), **graph and community layers** under `src/graph/`, and **hybrid ranking** under `src/retrieval/`.

---

## Architecture (software)

High-level data flow:

1. **PDF extraction** — raw pages from `data/raw/` (default input name is configured in `src/config.py`).
2. **Page filtering** — heuristics plus optional LLM classification to drop non-substantive pages (TOC, copyright, etc.).
3. **Sentence splitting** — robust splitting with abbreviation handling.
4. **Semantic chunking** — groups sentences with embedding similarity; enforces min/max sentences, character bounds, and token-oriented splitting where configured.
5. **Chunk validation** — checks coverage so chunking does not drop material silently.
6. **SemRAG indexing / retrieval** — loads `chunks.json`, entity graph (`graph.gpickle`), and community summaries; builds embeddings; runs **local**, **global**, or **hybrid** retrieval with a learned or heuristic ranker.

Supporting modules include **entity extraction** (`src/extraction/`), **graph building and summarization** (`src/graph/`), **LLM answer generation** (`src/llm/`), and **prompts** under `prompts/`.

---

## Repository layout

| Path | Role |
|------|------|
| `src/main.py` | Orchestrator: pipeline and optional interactive Q&A |
| `src/config.py` | Paths, models, thresholds, `.env` loading |
| `src/chunking/` | PDF → sentences → semantic chunks |
| `src/retrieval/` | Embedder, stores, local/global search, hybrid ranker, `SemRAGRetriever` |
| `src/graph/` | Graph build, communities, summaries |
| `src/extraction/` | Entity / relationship extraction pipeline |
| `prompts/` | LLM prompt templates |
| `evaluation/` | RAG-style evaluation (see below) |
| `requirements.txt` | Python dependencies |

Large or private artifacts (virtualenv, `.env`, generated `data/`, logs, most of `evaluation/` scripts, optional `src/integration/` and `src/observability/`) are excluded via `.gitignore`; clone the repo and regenerate `data/` from your own PDFs.

---

## Quickstart

### 1. Clone and environment

```bash
git clone https://github.com/Bhargav-0718/Ambedkar-SemRAG.git
cd Ambedkar-SemRAG
python -m venv venv
```

**Windows (PowerShell):**

```powershell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure API keys

Copy `.env.example` to `.env` and set at least:

- `GOOGLE_API_KEY` — required for Gemini embeddings (and typical LLM calls in this stack).

`src/config.py` loads `.env` from the project root automatically.

### 3. Add your corpus

Create `data/raw/` and place your PDF there. By default `src/config.py` expects `Volume1.pdf`; adjust `INPUT_PDF` / paths in `config.py` if your filenames differ.

### 4. Run the pipeline

From the repository root:

```bash
python -m src.main --mode pipeline
```

Other modes:

```bash
python -m src.main --mode qa      # Q&A only (requires prior artifacts)
python -m src.main --mode both    # pipeline then interactive Q&A
```

Prior stages (entity graph, summaries, etc.) must be present where `SemRAGRetriever` expects them (`data/entities/`). If you are starting fresh, run the graph and extraction pipelines documented in your local workflow or extend the orchestrator as needed.

---

## Evaluation

Tracked evaluation entry points:

```bash
python -m evaluation.run_retrieval_for_questions
python -m evaluation.ragas_evaluator_modified
```

They expect JSON fixtures under `evaluation/datasets/` and write under `evaluation/results/` (ignored by git). Ensure `GOOGLE_API_KEY` is set and graph/chunk artifacts exist under `data/`.

---

## Citation

**Repository:**

```bibtex
@software{ambedkar_semrag,
  title        = {Ambedkar-SemRAG},
  author       = {Bhargav},
  year         = {2026},
  url          = {https://github.com/Bhargav-0718/Ambedkar-SemRAG},
  note         = {SemRAG-style retrieval system for Ambedkar corpus}
}
```

**SemRAG (methodological basis):**

```bibtex
@article{semrag2025,
  title   = {SemRAG: Semantically-Enhanced Retrieval-Augmented Generation},
  author  = {Li, Zhenyu and others},
  journal = {arXiv preprint arXiv:2507.21110},
  year    = {2025},
  url     = {https://arxiv.org/abs/2507.21110}
}
```

Replace or extend with the bibliographic entry for `Paper_Draft_1.pdf` when you publish it.

---

## License

Add a `LICENSE` file to state terms (e.g. MIT, Apache-2.0) if you want open redistribution; this repository did not ship a license file by default.

---

## Acknowledgments

Built around the SemRAG design ([arXiv:2507.21110](https://arxiv.org/abs/2507.21110)) and adapted for the Dr. Ambedkar English corpus and evaluation workflows described in the project paper draft.
