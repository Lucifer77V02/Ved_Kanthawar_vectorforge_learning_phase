# CampusHelp AI (Project Vectorforge)

A Retrieval-Augmented Generation (RAG) web application that answers student questions strictly from the official **NITK Surathkal Academic & Hostel Rulebook** (`data/campus_handbook.pdf`), comparing **No RAG (Vanilla LLM)** against **Keyword (BM25)**, **Semantic (ChromaDB)**, and **Hybrid (Reciprocal Rank Fusion)** retrieval.

---

## Demo Video

> **Video Walkthrough (Google Drive):** [Watch CampusHelp AI Demo Video](https://drive.google.com/file/d/1oaH9G5oyZn6f_1aems4SY7zMEqprB9gh/view?usp=sharing)
>
> *Replace `YOUR_GDRIVE_FILE_ID` above with your uploaded Google Drive video link (make sure sharing is set to "Anyone with the link can view").*

The short demo covers:
1. What I built across Stages 1–4 (chunking & dual indexing, BM25 + vector hybrid search, FastAPI RAG backend with local `Qwen/Qwen2.5-1.5B-Instruct`, and the Streamlit UI).
2. Live comparison of **No RAG** vs **Hybrid Search** and inspecting the **View Retrieved Sources** panel, plus safe refusal on an out-of-handbook question.

---

## Architecture & Stages

| Stage | Component | Implementation |
| --- | --- | --- |
| **Stage 1** | Document Processing & Dual Indexing | `retriever.py` extracts `data/campus_handbook.pdf` via `pypdf`, splits text with `RecursiveCharacterTextSplitter` (`chunk_size=300`, `chunk_overlap=50`, 120 chunks), embeds with `sentence-transformers/all-MiniLM-L6-v2`, and stores vectors in ChromaDB (`storage/chroma`) + JSON chunks (`storage/indexed_chunks.json`). |
| **Stage 2** | Retrieval & Comparison | `CampusHelpRetriever` in `retriever.py` implements BM25 (`rank-bm25`), Cosine Vector Search (ChromaDB), and Hybrid RRF (`k=60`). Evaluated with `run_experiments.py`. |
| **Stage 3** | FastAPI + Hugging Face RAG Backend | `backend.py` exposes `GET /health` and `POST /ask` (`search_mode`: `keyword`, `semantic`, `hybrid`, `none`). Grounds Top-3 chunks in a strict prompt and runs `Qwen/Qwen2.5-1.5B-Instruct` locally (`HF_LOCAL=true`) or via Hugging Face Inference API. |
| **Stage 4** | Streamlit UI & Stress Testing | `app.py` provides the interactive web interface with search-mode switching, sample questions, and an expandable **View Retrieved Sources** panel. Analysis is documented in `lab_log.md`. |

---

## Setup & Installation

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   Copy `.env.example` to `.env` and fill in your settings (never commit `.env`):
   ```bash
   cp .env.example .env
   ```
   - For local inference (used in this project): set `HF_LOCAL=true` and `HF_MODEL=Qwen/Qwen2.5-1.5B-Instruct`.
   - For remote Hugging Face Router inference: set `HF_LOCAL=false`, `HF_TOKEN=<your_token>`, and `HF_MODEL=Qwen/Qwen2.5-7B-Instruct`.

3. **Build the Stage 1 index (if `storage/` is not already built):**
   ```bash
   python retriever.py
   ```

---

## Running the Application

Start the backend and frontend in two separate terminals from the project root:

**Terminal 1 — FastAPI Backend (`http://localhost:8000`):**
```bash
uvicorn backend:app --reload
```
- Interactive Swagger docs: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/health`

**Terminal 2 — Streamlit Frontend (`http://localhost:8501`):**
```bash
streamlit run app.py
```

---

## API Usage (`POST /ask`)

Request body:
```json
{
  "query": "What is grade I and what happens if a student receives I grade?",
  "search_mode": "hybrid"
}
```
Supported `search_mode` values: `"hybrid"`, `"semantic"`, `"keyword"`, `"none"`.

---

## Screenshots

Save your two Stage 4 screenshots in the `screenshots/` directory using the names below:

1. **No RAG vs. Hybrid Search Comparison:**
   `screenshots/comparison_no_rag_vs_hybrid.png`
2. **Expanded "View Retrieved Sources" Panel:**
   `screenshots/retrieved_sources_expanded.png`

---

## Submission Files

- `retriever.py` — Stage 1 & 2 indexer and retriever (BM25, ChromaDB, RRF Hybrid)
- `backend.py` — Stage 3 FastAPI RAG backend (`/health`, `/ask`)
- `app.py` — Stage 4 Streamlit frontend
- `requirements.txt` — Python dependencies
- `lab_log.md` — Stage 2 comparison table, Stage 4 stress-test analysis, and Gao et al. (Section II) takeaways
- `screenshots/` — Required UI screenshots
- `README.md` — Project documentation and demo video link
