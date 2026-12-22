from langchain_neo4j import Neo4jGraph, GraphCypherQAChain
from langchain_aws import ChatBedrock
from langchain.chat_models import init_chat_model
from langchain_text_splitters import RecursiveCharacterTextSplitter
# from docling.document_converter import DocumentConverter
from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import date
from enum import Enum
from RAG_system.retriever import load_data
from RAG_system.graphRAG.modelStructure import PolicyClauseExtraction
import os
from dotenv import load_dotenv
load_dotenv(override=True)

# Initialize Neo4j connection
graph = Neo4jGraph(url=os.getenv("NEO4J_URI"), username=os.getenv("NEO4J_USERNAME"), password=os.getenv("NEO4J_PASSWORD"))

chunks = load_data()

model = ChatBedrock(
    model="amazon.nova-pro-v1:0",
    temperature=0.0,
    max_tokens=1024,
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY")
)

EXTRACTION_PROMPT = """
    You are an information extraction engine.

    Your task:
    From the provided policy text chunk, extract structured policy information.

    Rules:

    1. A clause is a policy topic unit (e.g., "Working hours and overtime", "Diversity & Inclusion, Equal Opportunity").
    2. Extract stakeholder mentioned explicitly (Employee, Partner, Board, Government, etc).
    3. Extract legal or regulatory references explicitly mentioned.
    4. Do NOT invent information or made by yoursef.
    5. If something does not exist, return empty list.
Text:
{chunk}

"""

model_with_structure = model.with_structured_output(PolicyClauseExtraction)

all_extractions = []
for i, chunk in enumerate(chunks):
    print(f"Processing chunk {i+1}/{len(chunks)}...")
    response = model_with_structure.invoke(
        EXTRACTION_PROMPT.format(chunk=chunk.get("text", ""))
    )
    all_extractions.append(response)
    print(f"Extracted: {response.clauseTitle}")


for extraction in all_extractions:
    # Create PolicyClause node
    clause_query = """
    MERGE (clause:PolicyClause {title: $title})
    SET clause.text = $text
    RETURN clause
    """
    graph.query(clause_query, {
        "title": extraction.clauseTitle,
        "text": extraction.clauseText
    })

    # Create Stakeholder nodes and relationships
    for stakeholder in extraction.stakeHolder:
        stakeholder_query = """
        MERGE (s:Stakeholder {name: $name})
        WITH s
        MATCH (c:PolicyClause {title: $clauseTitle})
        MERGE (c)-[:AFFECTS]->(s)
        """
        graph.query(stakeholder_query, {
            "name": stakeholder,
            "clauseTitle": extraction.clauseTitle
        })

    # Create Regulation nodes and relationships
    for regulation in extraction.regulations:
        regulation_query = """
        MERGE (r:Regulation {name: $name})
        WITH r
        MATCH (c:PolicyClause {title: $clauseTitle})
        MERGE (c)-[:REFERENCES]->(r)
        """
        graph.query(regulation_query, {
            "name": regulation,
            "clauseTitle": extraction.clauseTitle
        })







 