"""Conversation memory for the RAG chatbot.

Two layers:
  1. Short-term: the last `window` turns, kept verbatim.
  2. Long-term:  older turns are folded into a rolling summary by the LLM,
                 so the prompt stays bounded however long the chat runs.

The class takes an `llm` callable (str -> str) instead of importing the model,
so it has no dependency on generate.py and is easy to test with a fake.
"""
from typing import Callable

SUMMARY_PROMPT = """Update the running summary of a conversation.
Keep names, entities, decisions and facts the user stated. Be concise (max 150 words).

Current summary:
{summary}

New messages to fold in:
{messages}

Updated summary:
"""

CONDENSE_PROMPT = """Given the conversation and a follow-up question, rewrite the follow-up as a
standalone question that makes sense without the conversation (resolve pronouns like
"it", "that policy", "the second one"). If it is already standalone, return it unchanged.
Return ONLY the question.

Conversation:
{history}

Follow-up question: {question}

Standalone question:
"""


class ConversationMemory:
    def __init__(self, llm: Callable[[str], str], window: int = 4):
        self.llm = llm
        self.window = window           
        self.turns: list[tuple[str, str]] = []
        self.summary: str = ""

    def add_turn(self, user: str, assistant: str) -> None:
        self.turns.append((user, assistant))
        if len(self.turns) > self.window:
            overflow = self.turns[: -self.window]
            self.turns = self.turns[-self.window:]
            self._fold_into_summary(overflow)

    def _fold_into_summary(self, old_turns: list[tuple[str, str]]) -> None:
        messages = "\n".join(f"User: {u}\nAssistant: {a}" for u, a in old_turns)
        self.summary = self.llm(
            SUMMARY_PROMPT.format(summary=self.summary or "(none)", messages=messages)
        ).strip()

    def clear(self) -> None:
        self.turns, self.summary = [], ""

    def history_text(self) -> str:
        parts = []
        if self.summary:
            parts.append(f"Summary of earlier conversation:\n{self.summary}")
        if self.turns:
            parts.append("\n".join(f"User: {u}\nAssistant: {a}" for u, a in self.turns))
        return "\n\n".join(parts)

    def condense_query(self, question: str) -> str:
        history = self.history_text()
        if not history:
            return question
        return self.llm(CONDENSE_PROMPT.format(history=history, question=question)).strip()
