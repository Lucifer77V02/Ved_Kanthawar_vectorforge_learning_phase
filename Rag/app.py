"""CampusHelp AI Stage 4: Streamlit frontend for testing RAG vs. Vanilla LLM.

Run the backend first:
    uvicorn backend:app --reload

Then run this frontend:
    streamlit run app.py
"""

from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st

BACKEND_BASE_URL = os.getenv("CAMPUSHELP_BACKEND_URL", "http://localhost:8000").rstrip("/")
ASK_ENDPOINT = f"{BACKEND_BASE_URL}/ask"
REQUEST_TIMEOUT_SECONDS = 180.0

SEARCH_MODE_OPTIONS: dict[str, str] = {
    "Hybrid Search": "hybrid",
    "Semantic Search": "semantic",
    "Keyword Search": "keyword",
    "No RAG (Vanilla LLM)": "none",
}

SAMPLE_QUESTIONS = [
    "What is the use of Form F1.5?",
    "What would happen if I skip end semester exam since I was admitted to hospital?",
    "What is grade I and what happens if a student receives I grade?",
    "What are the credit requirements for a degree?",
    "Who won the 2026 Cricket World Cup?",
]


def query_backend(query: str, search_mode: str) -> dict[str, Any]:
    """Send a question to the FastAPI /ask endpoint and return the JSON payload."""
    with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS) as client:
        response = client.post(
            ASK_ENDPOINT,
            json={"query": query, "search_mode": search_mode},
        )
    if response.status_code != 200:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise RuntimeError(f"Backend returned HTTP {response.status_code}: {detail}")
    return response.json()


def format_source_header(index: int, source: dict[str, Any]) -> str:
    """Build a readable header line for one retrieved chunk."""
    chunk_id = source.get("id", f"chunk_{index}")
    parts = [f"{index}. {chunk_id}"]
    if "rrf_score" in source:
        parts.append(f"RRF: {source['rrf_score']:.4f}")
    elif "score" in source:
        parts.append(f"Score: {source['score']:.4f}")
    if "rank" in source:
        parts.append(f"Rank: {source['rank']}")
    return " | ".join(parts)


def main() -> None:
    st.set_page_config(
        page_title="CampusHelp AI",
        page_icon="🎓",
        layout="centered",
    )

    st.title("CampusHelp AI")
    st.markdown(
        "Ask questions about the official **College Academic and Hostel Rulebook**. "
        "Switch between **No RAG (Vanilla LLM)** and **Keyword / Semantic / Hybrid** "
        "retrieval to compare grounded answers against ungrounded LLM responses."
    )

    with st.sidebar:
        st.subheader("Quick Sample Questions")
        st.caption("Click any question to fill the input box:")
        for idx, sample in enumerate(SAMPLE_QUESTIONS):
            if st.button(sample, key=f"sample_{idx}", use_container_width=True):
                st.session_state["question_input"] = sample

        st.divider()
        st.caption(f"Backend endpoint: `{ASK_ENDPOINT}`")

    selected_label = st.radio(
        "Search Mode",
        options=list(SEARCH_MODE_OPTIONS.keys()),
        index=0,
        horizontal=True,
        help="Choose whether to retrieve handbook chunks or ask the plain LLM directly.",
    )
    search_mode = SEARCH_MODE_OPTIONS[selected_label]

    question = st.text_area(
        "Your Question",
        key="question_input",
        placeholder="e.g., What is the hostel curfew time?",
        height=100,
    )

    ask_clicked = st.button("Ask", type="primary")

    if ask_clicked:
        cleaned_question = question.strip()
        if not cleaned_question:
            st.warning("Please enter a question before clicking Ask.")
            return

        with st.spinner(f"Running {selected_label}..."):
            try:
                result = query_backend(cleaned_question, search_mode)
            except httpx.ConnectError:
                st.error(
                    f"Could not connect to the backend at `{BACKEND_BASE_URL}`. "
                    "Start it in another terminal with:\n\n`uvicorn backend:app --reload`"
                )
                return
            except httpx.TimeoutException:
                st.error(
                    "The request timed out while waiting for the model to respond. "
                    "Local CPU inference can take a bit longer—please try again."
                )
                return
            except Exception as exc:
                st.error(str(exc))
                return

        st.session_state["last_result"] = result
        st.session_state["last_mode_label"] = selected_label

    if "last_result" in st.session_state:
        result = st.session_state["last_result"]
        mode_label = st.session_state.get("last_mode_label", result.get("search_mode", ""))
        sources: list[dict[str, Any]] = result.get("retrieved_sources", [])

        st.subheader("Answer")
        st.caption(f"Mode: **{mode_label}** | Model: `{result.get('model', 'unknown')}`")
        st.write(result.get("answer", ""))

        with st.expander("View Retrieved Sources", expanded=False):
            if result.get("search_mode") == "none":
                st.info("No RAG mode was selected — no handbook chunks were retrieved or sent to the model.")
            elif not sources:
                st.warning("No matching handbook chunks were retrieved.")
            else:
                for idx, source in enumerate(sources, start=1):
                    st.markdown(f"**{format_source_header(idx, source)}**")
                    metadata = source.get("metadata") or {}
                    if metadata:
                        st.caption(f"Metadata: {metadata}")
                    st.text(source.get("text", ""))
                    if idx < len(sources):
                        st.divider()


if __name__ == "__main__":
    main()
