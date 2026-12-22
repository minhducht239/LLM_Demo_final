import os
from functools import lru_cache
from langchain_openai import ChatOpenAI
from langchain_aws import ChatBedrock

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

def query_transformation(query:str) -> str:
    HyDE_PROMPT = f"""
    You are a document manager who knows much about job related to policy and procedures in a big company. You must answer the question based on the information you have and as much as style of a professional document manager.
    Question: {{question}}
    Example: 
        Q:what is the policy about working hours and overtime?
        A: The policy about working hours and overtime is as follows: Employees are expected to work 8 hours a day and 40 hours a week. Overtime is allowed only with prior approval from the manager and will be compensated according to the company's overtime policy. Employees are encouraged to maintain a healthy work-life balance and avoid excessive overtime.
    
    Answer:
    """
    return llm(HyDE_PROMPT.format(question=query)).strip()