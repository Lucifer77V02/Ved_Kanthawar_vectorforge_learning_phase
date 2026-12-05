CampusHelp AI Lab Notes (Stage 4 + Reading Reflection)

Model: `Qwen/Qwen2.5-1.5B-Instruct`. Inference via `backend.py` using Hugging Face transformers. Frontend and backend: `app.py` (Streamlit) → `http://localhost:8000/ask` (comprising of both `backend.py` and `retriever.py`)
1. Non-RAG and RAG solutions

Example A: Grade I (Q3)
Question: Please explain grade I and its implications.
Non-RAG (`search_mode="none"`): Hallucination occurred due to lack of handbook information. Based on generic pedagogical knowledge, the model falsely said that grade I meant “In Progress”. It also fabricated repercussions including “Remedial Work”, “Reassessment”, “Adjustment in Course Load” and even “expulsion”.
Hybrid-RAG (`search_mode="hybrid"`): Anchored in the NITK rulebook, after searching for and finding `chunk_0033`, `chunk_0017` and `chunk_0036`, the model correctly responded that:
> "The I grade represents an incomplete situation where the student has been absent from the end-of-semester examination. It is then converted to a regular letter grade, with a penalty of one grade point lower than the expected grade. If the student does not apply for the I grade, they receive a letter grade based on their in-semester performance."

Example B: Form 1.5 (Q1) – Over-conservative non-answer
Question: Please state Form 1.5’s function.
Non-RAG (`search_mode="none"`): Incorrectly identified that Form 1.5 is “normally utilised for detailing staff travel expenditure.”
Hybrid-RAG (`search_mode="hybrid"`): Despite initially (with `chunk_size=500` and more conservative non-answer phrasing) searching and locating `chunk_0037` (“Form F1.5 is for discontinuing a Minor programme”), the small 1.5B sized model excessively non-answered to this question. This was due to the query using `Form 1.5` rather than `Form F1.5`. By then amending `DEFAULT_CHUNK_SIZE` to 300 in `retriever.py` (thereby generating more compact and less noisy chunks) and further optimising the anchoring prompt within `backend.py`, the hybrid method correctly answered: “According to the handbook information retrieved, Form 1.5 is used for students to leave a Minor program.”

2. Keyword, Semantic and Hybrid search comparison (Stage 2)

Results from 4 test questions are detailed in `storage/stage2_comparison.csv`:

Question | Keyword | Semantic | Hybrid | Winner | Brief rationale
--- | --- | --- | --- | --- | ---
Q1 (Literal): What is the use of Form 1.5 ? | good | okay | good | Keyword | Keyword search effectively located chunks including the words ‘Form’ and ‘1.5’.
Q2 (Conceptual / Paraphrased): What would occur if I did not sit my mid-semester exam as I had been hospitalised? | bad | good | okay | Semantic | Whilst keyword search struggled to connect to appropriate chunks (due to handbook terminology such as ‘make-up examination’ and ‘medical emergencies’, as opposed to ‘did not sit’ or ‘hospitalisation’), semantic search effectively recognised the core concept and retrieved relevant chunks on both make-up examination and programme withdrawal. Hybrid search also included an irrelevant grade-related chunk.
Q3 (Dual): Please outline grade I and its implications. | good | okay | good | Hybrid | Hybrid search successfully located both grade I definition and its implications.
Q4 (Factual): Please detail the credit points needed for a degree. | okay | good | okay | Semantic | Semantic search consistently and effectively targeted chunks relating to degree credit point requirements.
Notable points:

Keyword outperformed semantic search (Q1 – Literal):
For the question “What is the use of Form 1.5 ?”, keyword search returned `chunk_0037` (which includes the phrase ‘Form F1.5’) as top ranked (Rank 1). Semantic search, by contrast, prioritised a generic forms information chunk (`chunk_0062`) as top ranked (Rank 1) and relegated `chunk_0037` to Rank 2. As such, keyword search is highly effective for data requiring precise terminology such as form numbers and codes.
Semantic outperformed keyword search (Q2 – Conceptual/Paraphrased and Q4 – Factual):
For the question "What would happen if I skip mid-semester exam since I was admitted to hospital?" (Q2), keyword search under-performed (`bad`) as the handbook does not utilise terms such as ‘did not sit’ or ‘hospitalisation’. Instead it employs vocabulary such as ‘make-up examination’ and ‘medical emergencies’. Semantic search (`good`) effectively recognised the central concept and therefore successfully searched for and found pertinent information about make-up exams and programme withdrawal. Likewise, for the question "what are the credit requirements for a degree?" (Q4), semantic search remained tightly focused on information concerning degree credit point requirements (`good`) compared to keyword search (`okay`).
Hybrid (RRF) performance:
Hybrid search using Reciprocal Rank Fusion (`k=60`) proved to be an effective, well-rounded search type. It emulated keyword search’s (`good`) effectiveness for Q1. For Q3 (“Please outline grade I and its implications.”), it out-perfomed by integrating keyword and semantic search results – the former identifying literal ‘I grade’ information and the latter providing contextual information. Hybrid search also produced `okay` results for Q2 and Q4. Occasionally, however, this was slightly compromised by one of the two sub-searches retrieving a loosely relevant chunk.

3. Non-Answerable question and safe non-answer

Question: Who won the 2026 Cricket World Cup?
Non-RAG (`search_mode="none"`): Could not non-answer and therefore hallucinated, providing old and incorrect information that "England & Wales claimed victory in the 2023 Cricket World Cup held in Australia and New Zealand"
Hybrid-RAG (`search_mode="hybrid"`): The app safely non-answered. It precisely output:
> "I could not find this information in the campus handbook."
Although ChromaDB and BM25 always produce the top 3 chunks (`chunk_0032`, `chunk_0040` and `chunk_0031`), none of these refer to cricket or the 2026 World Cup. Furthermore, the stringent system prompt within `backend.py` ("Based on the provided chunks from the handbook, Form 1.5 is used for discontinuing a Minor program." If the context does not contain enough information to answer, reply with exactly this sentence...) compelled `Qwen/Qwen2.5-1.5B-Instruct` to non-answer, rather than defaulting to its parametric memory.

4. Reading Reflection: Gao et al. (2023/2024) Section II – RAG overview

Relationships between Gao et al.’s Section II (RAG overview, arXiv:2312.10997) and CampusHelp AI:

Indexing Process (Information extraction, chunking and dual-indexing):
Section II details the indexing phase within Naive RAG, which involves data cleansing, chunking and vector encoding. We executed this within `retriever.py` by firstly extracting information from `data/campus_handbook.pdf`, then chunking it and finally indexing both a dense vector index (ChromaDB) and a sparse index (BM25).
Retrieval and Hybrid search (Going beyond simple dense search):
Section II illustrates how RAG develops from singular retrieval approaches to integrate diverse retrieval sources in order to cater for both literal and conceptual searches. Throughout Stage 2 (`run_experiments.py` and `retriever.py`), we witnessed this first-hand. Keyword search was most effective for literal form code searches (such as `Form 1.5`). Dense search was most suitable for conceptual medical absence related questions. Hybrid search (`hybrid_search`) effectively integrated these two search types so as to optimally balance recall.
Generation and anchoring (Reducing hallucination):
Section II discusses how LLM generation should be guided by retrieved information in order to minimise hallucination and reliance on dated parametric information. Within `backend.py` (`build_grounded_messages`), we adhered to this by establishing a rigorous system prompt. This dictated that retrieved chunks were to be treated as source information only, and that if there was insufficient source information then the model was to precisely non-answer. This effectively prevented `Qwen/Qwen2.5-1.5B-Instruct` from hallucinating about both the 2026 Cricket World Cup and Grade I.