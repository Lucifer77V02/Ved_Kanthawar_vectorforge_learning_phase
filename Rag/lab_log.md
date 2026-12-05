# CampusHelp AI — Lab Log (Stage 4 & Reading Reflection)

**Model tested:** `Qwen/Qwen2.5-1.5B-Instruct` (local Hugging Face transformers inference via `backend.py`)  
**Frontend & Backend:** `app.py` (Streamlit) → `http://localhost:8000/ask` (`backend.py` + `retriever.py`)

---

## 1. Where No RAG Hallucinated vs. How RAG Fixed It

### Example A: Grade `I` Policy (Q3)
- **Question:** *"What is grade I and what happens if a student receives I grade?"*
- **No RAG (`search_mode="none"`) — Hallucination:**  
  Without handbook context, the plain LLM guessed from general academic assumptions: it defined Grade I as `"In Progress"` and invented consequences such as `"Remedial Work"`, `"Reassessment"`, `"Adjustment in Course Load"`, and `"expulsion"`.
- **Hybrid RAG (`search_mode="hybrid"`) — Grounded Fix:**  
  Retrieving `chunk_0033`, `chunk_0017`, and `chunk_0036` grounded the model in the NITK rulebook. The model accurately answered:  
  > *"The I grade represents an incomplete situation where the student has been absent from the end-of-semester examination. It is then converted to a regular letter grade, with a penalty of one grade point lower than the expected grade. If the student does not apply for the I grade, they receive a letter grade based on their in-semester performance."*

### Example B: Form 1.5 (Q1) — Over-cautious Abstention Observation
- **Question:** *"What is the use of Form 1.5?"*
- **No RAG (`search_mode="none"`):** Hallucinated that Form 1.5 is *"typically used for reporting expenses related to travel by employees."*
- **Hybrid RAG (`search_mode="hybrid"`):** Initially (with `chunk_size=500` and a stricter abstention phrasing), it retrieved `chunk_0037` (*"Form F1.5 is for discontinuing a Minor programme"*) yet the small 1.5B model over-abstained because the query wrote `Form 1.5` instead of `Form F1.5`. After reducing `DEFAULT_CHUNK_SIZE` to `300` in `retriever.py` (producing tighter, less noisy chunks) and refining the grounding prompt in `backend.py`, `hybrid` mode accurately answered: *"Based on the provided chunks from the handbook, Form 1.5 is used for discontinuing a Minor program."*

---

## 2. Retrieval Comparison: Keyword vs. Semantic vs. Hybrid (Stage 2)

Based on the 4-query evaluation in `storage/stage2_comparison.csv`:

| Question | Keyword result | Semantic result | Hybrid result | Winner | One-line reason |
| --- | --- | --- | --- | --- | --- |
| **Q1 (Exact-match):** What is the use of Form 1.5 ? | `good` | `okay` | `good` | **Keyword** | Keyword directly pointed to chunks containing terms like `"Form"` and `"1.5"`. |
| **Q2 (Conceptual / paraphrased):** What would happen if I skip mid-semester exam since I was admitted to hospital? | `bad` | `good` | `okay` | **Semantic** | Semantic ranked related chunks (make-up exam procedure, course withdrawal); hybrid included an unrelated grading chunk. |
| **Q3 (Mixed):** What is grade I and what happens if a student receives I grade? | `good` | `okay` | `good` | **Hybrid** | Hybrid retrieved both what an `I` grade is and what happens when an `I` grade is awarded. |
| **Q4 (Standard factual):** What are the credit requirements for a degree? | `okay` | `good` | `okay` | **Semantic** | Semantic search stayed focused on degree credit requirement criteria. |

Key observations:

- **Where Keyword beat Semantic (Q1 — Exact-match):**  
  For *"What is the use of Form 1.5 ?"*, BM25 **Keyword** search ranked `chunk_0037` (containing `Form F1.5`) at **Rank 1**, whereas **Semantic** search ranked a general forms table (`chunk_0062`) at Rank 1 and pushed `chunk_0037` to Rank 2. Exact lexical matching excels on form numbers and codes.
- **Where Semantic beat Keyword (Q2 — Conceptual/Paraphrased & Q4 — Standard Factual):**  
  For *"What would happen if I skip mid-semester exam since I was admitted to hospital?"* (Q2), **Keyword** search failed (`bad`) because the handbook uses terms like *"make-up examination"* and *"medical emergencies"* rather than *"skip"* or *"hospital"*. **Semantic** search (`good`) matched the underlying meaning and retrieved the make-up exam and withdrawal rules. Similarly, for *"what are the credit requirements for a degree?"* (Q4), **Semantic** search stayed focused on degree credit criteria (`good` vs. Keyword `okay`).
- **How Hybrid (RRF) performed:**  
  **Hybrid** search using Reciprocal Rank Fusion (`k = 60`) acted as a strong all-rounder: it matched Keyword's `good` performance on Q1, won Q3 (*"What is grade I and what happens if a student receives I grade?"*) by combining exact `"I grade"` matches with semantic context, and achieved `okay` on Q2 and Q4 (occasionally diluted when one of the two underlying rankers surfaced a weakly related chunk).

---

## 3. Unanswerable Question & Safe Refusal

- **Question:** *"Who won the 2026 Cricket World Cup?"*
- **No RAG (`search_mode="none"`):** Failed to refuse and hallucinated outdated/incorrect facts (*"England & Wales claimed victory in the 2023 Cricket World Cup held in Australia and New Zealand"*).
- **Hybrid RAG (`search_mode="hybrid"`):** **Yes, the app safely refused.** It returned the exact fallback sentence:  
  > *"I could not find this information in the campus handbook."*  
- **Why:** Even though ChromaDB and BM25 always return Top-3 chunks (`chunk_0032`, `chunk_0040`, `chunk_0031`), none of those chunks mention cricket or the 2026 World Cup. The strict grounding instruction in `backend.py` (*"Answer the student's question using ONLY the handbook context... If the context does not contain enough information to answer, reply with exactly this sentence..."*) forced `Qwen/Qwen2.5-1.5B-Instruct` to abstain instead of falling back on parametric memory.

---

## 4. Reading Reflection: Gao et al. (2023/2024), Section II — Overview of RAG

Three connections between Section II (*Overview of RAG*, arXiv:2312.10997) and CampusHelp AI:

1. **Indexing Pipeline (Data Extraction & Chunking → Dual Index):**  
   Section II describes Naive RAG's indexing stage as cleaning raw documents, splitting them into chunks, and encoding them into vector representations. In `retriever.py`, we implemented this by extracting `data/campus_handbook.pdf`, chunking it into `storage/indexed_chunks.json`, and indexing the chunks into both a dense ChromaDB vector store and a sparse BM25 index.
2. **Retrieval & Hybrid Search (Moving Beyond Basic Dense Retrieval):**  
   Section II explains how RAG evolves beyond basic single-method retrieval toward combining complementary retrieval signals to handle both lexical and semantic queries. In Stage 2 (`run_experiments.py` and `retriever.py`), we saw this firsthand: BM25 won on exact form codes (`Form 1.5`), dense embeddings won on paraphrased medical-leave questions, and Reciprocal Rank Fusion (`hybrid_search`) fused both rankings for balanced recall.
3. **Generation & Grounding Constraints (Mitigating Hallucination):**  
   Section II frames the generation step as conditioning the LLM on retrieved context to reduce hallucination and out-of-date parametric knowledge. In `backend.py` (`build_grounded_messages`), we enforced this with a strict system prompt that treats retrieved chunks as reference data only and mandates an exact abstention sentence when evidence is missing—which successfully stopped `Qwen/Qwen2.5-1.5B-Instruct` from hallucinating on the 2026 Cricket World Cup and Grade `I` queries.
