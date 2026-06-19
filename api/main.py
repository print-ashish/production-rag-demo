"""FastAPI server for RAG demo."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from configs.settings import settings
from generation.service import RAGService

_service: RAGService | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _service
    settings.logs_dir.mkdir(parents=True, exist_ok=True)
    _service = RAGService()
    yield


app = FastAPI(title="CloudFlow RAG Demo", version="1.0.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str
    conversation_id: str | None = None
    user_acl: list[str] | None = Field(default=None, description="ACL tags e.g. ['public'] or ['engineering']")
    retrieval_mode: Literal["vector_only", "hybrid", "hybrid_rerank"] = "hybrid_rerank"


class AskResponse(BaseModel):
    answer: str
    citations: list[dict[str, Any]]
    confidence: float
    refused: bool
    query: str
    rewritten_query: str
    conversation_id: str
    retrieval_mode: str
    timings_ms: dict[str, float]


@app.get("/health")
def health():
    if not _service:
        return {"status": "ok", "chunks_indexed": 0, "vectors_in_chroma": 0}
    return {
        "status": "ok",
        "chunks_indexed": len(_service.index.chunks),
        "vectors_in_chroma": _service.index.vector_store.count,
        "vector_db": "chroma-ephemeral" if settings.vector_db_ephemeral else "chroma-persistent",
    }


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    if not _service:
        raise HTTPException(status_code=503, detail="Service not initialized")
    resp = _service.ask(
        question=req.question,
        conversation_id=req.conversation_id,
        user_acl=req.user_acl,
        retrieval_mode=req.retrieval_mode,
    )
    return AskResponse(
        answer=resp.answer,
        citations=resp.citations,
        confidence=resp.confidence,
        refused=resp.refused,
        query=resp.query,
        rewritten_query=resp.rewritten_query,
        conversation_id=resp.conversation_id,
        retrieval_mode=resp.retrieval_mode,
        timings_ms=resp.timings_ms,
    )


@app.post("/reindex")
def reindex(force: bool = True):
    if not _service:
        raise HTTPException(status_code=503, detail="Service not initialized")
    count = _service.reindex(force=force)
    return {"status": "ok", "chunks_indexed": count}


def main():
    import uvicorn

    uvicorn.run("api.main:app", host=settings.api_host, port=settings.api_port, reload=False)


if __name__ == "__main__":
    main()
