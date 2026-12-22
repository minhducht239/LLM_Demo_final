import json
import os
from functools import lru_cache
from dotenv import load_dotenv
# from langchain_openai import ChatOpenAI
from langchain_aws import ChatBedrock

load_dotenv()

# client = ChatOpenAI(
#     model_name="gpt-4.1-mini",
#     temperature=0.0,
#     max_tokens=1024,
#     openai_api_key=os.getenv("OPENAI_API_KEY")
# )

@lru_cache(maxsize=1)
def get_client() -> ChatBedrock:
    """Bedrock chat client, created on first use."""
    return ChatBedrock(
        model_id="amazon.nova-pro-v1:0",
        temperature=0.0,
        max_tokens=1024,
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
    )

def llm(prompt: str, max_tokens: int = 1024) -> str:
    """Plain str -> str call; used by ConversationMemory for summaries/rewrites."""
    return get_client().invoke(prompt, max_tokens=max_tokens).content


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
