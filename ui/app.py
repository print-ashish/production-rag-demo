"""Streamlit UI for RAG demo."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.settings import settings
from generation.service import RAGService

st.set_page_config(page_title="CloudFlow RAG Demo", page_icon="📚", layout="wide")

st.title("CloudFlow Documentation Assistant")
st.caption("Production-style RAG with hybrid retrieval, reranking, citations, and ACL filtering")


@st.cache_resource
def get_service() -> RAGService:
    os.environ.setdefault("USE_MOCK_LLM", "true")
    settings.use_mock_llm = True
    return RAGService()


if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Settings")
    retrieval_mode = st.selectbox(
        "Retrieval mode",
        ["hybrid_rerank", "hybrid", "vector_only"],
        help="Compare vector-only vs hybrid vs hybrid+rerank",
    )
    acl_preset = st.selectbox(
        "User access",
        ["public (default)", "engineering", "hr", "engineering + hr"],
    )
    acl_map = {
        "public (default)": None,
        "engineering": ["engineering", "public"],
        "hr": ["hr", "public"],
        "engineering + hr": ["engineering", "hr", "public"],
    }
    user_acl = acl_map[acl_preset]

    if st.button("New conversation"):
        st.session_state.conversation_id = None
        st.session_state.messages = []
        st.rerun()

    if st.button("Reindex corpus"):
        with st.spinner("Rebuilding index..."):
            svc = get_service()
            count = svc.reindex(force=True)
            st.success(f"Indexed {count} chunks")
            get_service.clear()

    st.divider()
    st.markdown("**Demo questions**")
    demos = [
        "What error code is returned for invalid API keys?",
        "ERR-EXEC-503",
        "Compare Free and Pro execution limits",
        "What is the weather in Tokyo?",
        "What is the on-call escalation procedure?",
    ]
    for d in demos:
        if st.button(d, key=f"demo_{d[:20]}"):
            st.session_state.demo_question = d

service = get_service()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("citations"):
            with st.expander("Sources"):
                for c in msg["citations"]:
                    st.markdown(
                        f"**[{c['doc_id']}: {c['section']}]** "
                        f"(score: {c['rerank_score']:.3f})\n\n{c['excerpt']}"
                    )

question = st.chat_input("Ask about CloudFlow documentation...")
if hasattr(st.session_state, "demo_question"):
    question = st.session_state.pop("demo_question", None) or question

if question:
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating..."):
            resp = service.ask(
                question=question,
                conversation_id=st.session_state.conversation_id,
                user_acl=user_acl,
                retrieval_mode=retrieval_mode,
            )
            st.session_state.conversation_id = resp.conversation_id

        if resp.refused:
            st.warning(f"Low confidence ({resp.confidence:.2f}) — refused to answer")

        st.markdown(resp.answer)

        col1, col2, col3 = st.columns(3)
        col1.metric("Confidence", f"{resp.confidence:.2f}")
        col2.metric("Mode", resp.retrieval_mode)
        col3.metric("Latency", f"{sum(resp.timings_ms.values()):.0f} ms")

        with st.expander("Retrieval details"):
            st.write(f"**Original query:** {resp.query}")
            st.write(f"**Rewritten query:** {resp.rewritten_query}")
            st.write(f"**Timings:** {resp.timings_ms}")
            for c in resp.citations:
                st.markdown(
                    f"**[{c['doc_id']}: {c['section']}]** rerank={c['rerank_score']:.3f}\n\n{c['excerpt']}"
                )

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": resp.answer,
                "citations": resp.citations,
            }
        )
