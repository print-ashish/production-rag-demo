"""Streamlit UI for CloudFlow RAG demo."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.settings import settings
from generation.llm import llm_enabled
from generation.service import RAGService

st.set_page_config(
    page_title="CloudFlow Docs",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .block-container { padding-top: 1.25rem; max-width: 960px; }
    .hero {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
    }
    .hero h1 { font-size: 1.6rem; margin: 0 0 .25rem 0; color: #0f172a; }
    .hero p { margin: 0; color: #64748b; font-size: .92rem; }
    .badge {
        display: inline-block;
        padding: .15rem .55rem;
        border-radius: 6px;
        font-size: .72rem;
        font-weight: 600;
        margin-right: .35rem;
        margin-bottom: .5rem;
    }
    .badge-ok { background: #dcfce7; color: #166534; }
    .badge-warn { background: #ffedd5; color: #9a3412; }
    .badge-info { background: #dbeafe; color: #1e40af; }
    .source-card {
        background: #fff;
        border: 1px solid #e2e8f0;
        border-left: 3px solid #2563eb;
        border-radius: 8px;
        padding: .75rem .9rem;
        margin-bottom: .5rem;
    }
    .source-title { font-weight: 600; color: #0f172a; font-size: .88rem; }
    .source-meta { color: #64748b; font-size: .75rem; margin-bottom: .35rem; }
    .source-excerpt { color: #334155; font-size: .84rem; line-height: 1.4; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def get_service() -> RAGService:
    return RAGService()


def render_sources(citations: list[dict]) -> None:
    if not citations:
        return
    st.markdown("**Sources**")
    for c in citations:
        st.markdown(
            f"""<div class="source-card">
<div class="source-title">{c['doc_id']} · {c['section']}</div>
<div class="source-meta">score {c['rerank_score']:.3f}</div>
<div class="source-excerpt">{c['excerpt']}</div></div>""",
            unsafe_allow_html=True,
        )


if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Sidebar ---
with st.sidebar:
    st.markdown("### Settings")

    if llm_enabled():
        st.success(f"Groq · {settings.llm_model}")
    else:
        st.warning("Mock mode — add GROQ_API_KEY to .env")

    retrieval_mode = st.selectbox(
        "Retrieval mode",
        ["hybrid_rerank", "hybrid", "vector_only"],
    )
    acl_preset = st.selectbox(
        "Access level",
        ["public", "engineering", "hr", "engineering + hr"],
    )
    acl_map = {
        "public": None,
        "engineering": ["engineering", "public"],
        "hr": ["hr", "public"],
        "engineering + hr": ["engineering", "hr", "public"],
    }
    user_acl = acl_map[acl_preset]

    c1, c2 = st.columns(2)
    with c1:
        new_chat = st.button("New chat", use_container_width=True, type="secondary")
    with c2:
        reindex = st.button("Reindex", use_container_width=True, type="secondary")

    if new_chat:
        st.session_state.conversation_id = None
        st.session_state.messages = []
        st.rerun()

    if reindex:
        with st.spinner("Rebuilding index..."):
            count = get_service().reindex(force=True)
            get_service.clear()
        st.success(f"Indexed {count} chunks")

    st.divider()
    st.markdown("**Example questions**")
    demos = [
        "What error code is returned for invalid API keys?",
        "ERR-EXEC-503",
        "Compare Free and Pro execution limits",
        "What is the weather in Tokyo?",
        "What is the on-call escalation procedure?",
    ]
    demo_pick = st.radio("Pick one", demos, label_visibility="collapsed")
    use_demo = st.button("Ask selected", use_container_width=True, type="primary")

# --- Header ---
status_badge = "badge-ok" if llm_enabled() else "badge-warn"
status_text = "Groq connected" if llm_enabled() else "Mock mode"
st.markdown(
    f"""<div class="hero">
<span class="badge {status_badge}">{status_text}</span>
<span class="badge badge-info">{settings.llm_model}</span>
<h1>CloudFlow Documentation Assistant</h1>
<p>Hybrid RAG with BM25 + vectors, reranking, citations, and ACL filtering.</p>
</div>""",
    unsafe_allow_html=True,
)

service = get_service()

# --- Chat history ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta"):
            st.caption(msg["meta"])
        if msg.get("citations"):
            with st.expander(f"View {len(msg['citations'])} sources"):
                render_sources(msg["citations"])

# --- Input ---
question = st.chat_input("Ask about CloudFlow documentation...")
if use_demo:
    question = demo_pick

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching and generating..."):
            resp = service.ask(
                question=question,
                conversation_id=st.session_state.conversation_id,
                user_acl=user_acl,
                retrieval_mode=retrieval_mode,
            )
            st.session_state.conversation_id = resp.conversation_id

        if resp.refused:
            st.warning("Low confidence — not enough relevant docs found.")

        st.markdown(resp.answer)

        total_ms = sum(resp.timings_ms.values())
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Confidence", f"{resp.confidence:.0%}")
        m2.metric("Mode", resp.retrieval_mode)
        m3.metric("Sources", len(resp.citations))
        m4.metric("Latency", f"{total_ms:.0f} ms")

        render_sources(resp.citations)

        with st.expander("Debug info"):
            st.write(f"**Original query:** {resp.query}")
            st.write(f"**Rewritten query:** {resp.rewritten_query}")
            st.json(resp.timings_ms)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": resp.answer,
                "citations": resp.citations,
                "meta": f"{resp.retrieval_mode} · {len(resp.citations)} sources · {total_ms:.0f} ms",
            }
        )

elif not st.session_state.messages:
    st.info("Type a question below, or pick an example in the sidebar and click **Ask selected**.")
