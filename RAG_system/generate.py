import os
from functools import lru_cache
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"


@lru_cache(maxsize=1)
def get_client() -> Groq:
    """Groq chat client, created on first use."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set")
    return Groq(api_key=api_key)


def llm(prompt: str, max_tokens: int = 1024, model: str = DEFAULT_GROQ_MODEL) -> str:
    """Plain str -> str call; used by generate_text and ConversationMemory."""
    resp = get_client().chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=max_tokens,
    )
    return (resp.choices[0].message.content or "").strip()


def generate_text(query: str, retrieve: list[dict], max_tokens: int = 1024,
                  history: str = "") -> dict:
    context = "\n\n".join(
        f"[{h['source']}, page {h['page']}, score={h['score']:.3f}]\n{h['text']}" for h in retrieve
    )
    history_block = f"Conversation so far:\n{history}\n\n" if history else ""
 
    prompt = f"""Let's think step by step. Read the context below, then define the query and provide a detailed answer. For any information found in the context, cite the source and page number at the end of the answer in this schema:
        [source: <source>, page: <page>] (remove score).
        If the context does not contain enough information to answer the question, say "I don't know." Do not make up an answer.
        Use the conversation so far only to understand what the question refers to; facts must come from the context.

        {history_block}Context:
        {context}

        Question:
        {query}

        Answer:
    """
    text = llm(prompt, max_tokens=max_tokens)
    return {"query": query, "answer": text, "chunks": retrieve}
