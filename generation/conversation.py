"""Conversation memory and query rewriting for follow-ups."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from configs.settings import settings


@dataclass
class Message:
    role: str
    content: str


@dataclass
class Conversation:
    conversation_id: str
    messages: list[Message] = field(default_factory=list)


class ConversationStore:
    def __init__(self):
        self._sessions: dict[str, Conversation] = {}

    def get_or_create(self, conversation_id: str | None) -> Conversation:
        cid = conversation_id or str(uuid.uuid4())
        if cid not in self._sessions:
            self._sessions[cid] = Conversation(conversation_id=cid)
        return self._sessions[cid]

    def add_message(self, conversation_id: str, role: str, content: str) -> None:
        conv = self.get_or_create(conversation_id)
        conv.messages.append(Message(role=role, content=content))


def rewrite_query(question: str, history: list[Message]) -> str:
    """Rewrite follow-up into standalone query using LLM or heuristic fallback."""
    if not history:
        return question

    if settings.openai_api_key and not settings.use_mock_llm:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=settings.openai_api_key)
            context = "\n".join(f"{m.role}: {m.content}" for m in history[-6:])
            response = client.chat.completions.create(
                model=settings.llm_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Rewrite the user's latest question into a standalone search query "
                            "that includes necessary context from the conversation. "
                            "Return only the rewritten query, no explanation."
                        ),
                    },
                    {"role": "user", "content": f"Conversation:\n{context}\n\nLatest question: {question}"},
                ],
                temperature=0,
                max_tokens=150,
            )
            rewritten = response.choices[0].message.content.strip()
            if rewritten:
                return rewritten
        except Exception:
            pass

    # Heuristic fallback: prepend last user question context
    last_user = next((m.content for m in reversed(history) if m.role == "user"), None)
    last_assistant = next((m.content for m in reversed(history) if m.role == "assistant"), None)
    if last_user and len(question.split()) < 6:
        topic = last_assistant[:100] if last_assistant else last_user
        return f"{question} (context: {topic})"
    return question
