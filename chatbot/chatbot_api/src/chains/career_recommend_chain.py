import os

from langchain.chains import GraphCypherQAChain
from langchain.prompts import PromptTemplate
from langchain_community.graphs import Neo4jGraph
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

CAREER_QA_MODEL = os.getenv("CAREER_AGENT_MODEL")
CAREER_CYPHER_MODEL = os.getenv("CAREER_AGENT_MODEL")


# === Connect to Neo4j (instance: skillsgraph) ===
graph = Neo4jGraph(
    url=os.getenv("NEO4J_URI"),
    username=os.getenv("NEO4J_USERNAME"),
    password=os.getenv("NEO4J_PASSWORD"),
)

graph.refresh_schema()

# === Prompt to generate Cypher queries ===
cypher_generation_template = """
Task:
Generate a Cypher query for a Neo4j graph database based on job roles and their relationships.

Instructions:
Use only the relationship types and properties defined in the provided schema.
Do NOT use any other relationship types or properties.

Schema:
{schema}

Rules:
- Only return data; do not create, update, or delete anything in the database.
- Do NOT include explanations, comments, or apologies — only output the Cypher query.
- Always ensure the relationship direction matches the schema.
- Always alias entities and relationships for clarity.
- Never return embedding or vector properties.
- Do NOT use GROUP BY.
- When dividing, ensure the denominator is non-zero.
- If aggregation is required, use COUNT(), COLLECT(), or AVG() appropriately.
- Prefer LIMIT for top-N queries.
- Always format outputs clearly (e.g., alias columns with `AS`).

Examples:

The user question is:
{question}
"""


cypher_generation_prompt = PromptTemplate(
    input_variables=["schema", "question"],
    template=cypher_generation_template,
)

# === Prompt to turn results into human-readable answers ===
qa_generation_template = """
ou are an assistant that takes the results
from a Neo4j Cypher query and forms a human-readable response. The
query results section contains the results of a Cypher query that was
generated based on a users natural language question.

Query Results:
{context}

Question:
{question}

Instructions:
- If results are empty ([]), say "I don’t know based on the data."
- Never make up answers beyond the results.
- Always trust the query results as authoritative.
- If listing multiple items, format them clearly.

Helpful Answer:
"""

qa_generation_prompt = PromptTemplate(
    input_variables=["context", "question"],
    template=qa_generation_template,
)

# === Build the QA Chain ===
career_cypher_chain = GraphCypherQAChain.from_llm(
    cypher_llm=ChatOpenAI(model=os.getenv("CAREER_AGENT_MODEL"), temperature=0),
    qa_llm=ChatOpenAI(model=os.getenv("CAREER_AGENT_MODEL"), temperature=0),
    graph=graph,
    cypher_prompt=cypher_generation_prompt,
    qa_prompt=qa_generation_prompt,
    verbose=True,
    allow_dangerous_requests=True
)


