"""LangChain Groq LLM integration."""

from __future__ import annotations

from functools import lru_cache

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from configs.settings import settings

RoleMessage = SystemMessage | HumanMessage | AIMessage


@lru_cache(maxsize=1)
def get_chat_model() -> ChatGroq:
    if not settings.groq_api_key:
        raise RuntimeError("GROQ_API_KEY is not set")
    return ChatGroq(
        model=settings.llm_model,
        groq_api_key=settings.groq_api_key,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
    )


def llm_enabled() -> bool:
    return bool(settings.groq_api_key) and not settings.use_mock_llm


def _to_langchain(messages: list[dict[str, str]]) -> list[BaseMessage]:
    mapped: list[BaseMessage] = []
    for msg in messages:
        role, content = msg["role"], msg["content"]
        if role == "system":
            mapped.append(SystemMessage(content=content))
        elif role == "assistant":
            mapped.append(AIMessage(content=content))
        else:
            mapped.append(HumanMessage(content=content))
    return mapped


def chat_completion(
    messages: list[dict[str, str]],
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> str:
    """Invoke Groq via LangChain ChatGroq."""
    if settings.use_mock_llm or not settings.groq_api_key:
        raise RuntimeError("Groq LLM not configured")

    llm = get_chat_model()
    if temperature is not None or max_tokens is not None:
        llm = llm.bind(
            temperature=temperature if temperature is not None else settings.llm_temperature,
            max_tokens=max_tokens if max_tokens is not None else settings.llm_max_tokens,
        )

    response = llm.invoke(_to_langchain(messages))
    content = response.content
    if isinstance(content, str) and content.strip():
        return content.strip()
    if isinstance(content, list):
        text = "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
        if text.strip():
            return text.strip()
    raise RuntimeError("Empty LLM response")
