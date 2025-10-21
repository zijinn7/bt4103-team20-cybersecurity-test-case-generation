import os
from dotenv import load_dotenv
from langchain.chains import GraphCypherQAChain
from langchain_community.graphs import Neo4jGraph
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

# --- Load environment variables ---
load_dotenv()

CAREER_QA_MODEL = os.getenv("CAREER_AGENT_MODEL")
CAREER_CYPHER_MODEL = os.getenv("CAREER_AGENT_MODEL")

# --- Connect to your Neo4j Career Graph ---
graph = Neo4jGraph(
    url=os.getenv("NEO4J_URI"),
    username=os.getenv("NEO4J_USERNAME"),
    password=os.getenv("NEO4J_PASSWORD"),
)

# Refresh the schema from Neo4j
graph.refresh_schema()

# --- Cypher query generation prompt ---
cypher_generation_prompt = PromptTemplate.from_template("""
Task:
Generate a Cypher query for a Neo4j graph database that represents a Career Skill Graph.

Instructions:
- Use only relationship types and properties provided in the schema.
- Do NOT invent properties or relationships that do not exist.
- Do NOT modify data (no CREATE, DELETE, or MERGE without MATCH context).
- Ensure correct direction of relationships.
- Alias your variables for clarity.
- Avoid GROUP BY, and use IS NULL/IS NOT NULL for missing data.
- Generate only the Cypher query without any comments or explanations.                                                        

Schema:
{schema}

Graph Description:
Each node labeled :Job represents a developer job type.
Each :Job node has properties:
- name
- median_comp (Median Compensation)
- median_workexp (Median Years of Work Experience)
- top_language
- top_database
- top_platform
- top_webframe
Each relationship (:RELATED_TO) represents a potential career transition 
and has a property:
- weight (lower weight = easier or more beneficial transition)

Example Queries:
# 1. What skills do full-stack developers use?
MATCH (a:Job {{name: 'Developer, full-stack'}})
RETURN a.name AS job_title,
       a.top_language,
       a.top_database,
       a.top_platform,
       a.top_webframe,
       a.median_comp,
       a.median_workexp


# 2. Which jobs are most similar to 'Data Scientist'?
MATCH (a:Job {{name: 'Data scientist'}})-[r:RELATED_TO]->(b:Job)
RETURN b.name AS related_job, r.weight AS similarity_weight
ORDER BY similarity_weight ASC
LIMIT 5

# 3. Which jobs offer the highest salary increase from Backend Developer?
MATCH (a:Job {{name: 'Developer, back-end'}})-[r:RELATED_TO]->(b:Job)
RETURN b.name AS next_role,
       b.median_comp - a.median_comp AS salary_increase
ORDER BY salary_increase DESC
LIMIT 5

# 4. Which roles require the least additional experience from Business Analyst?
MATCH (a:Job {{name: 'Data or business analyst'}})-[r:RELATED_TO]->(b:Job)
WHERE b.median_workexp >= a.median_workexp
RETURN b.name AS next_role,
       b.median_workexp - a.median_workexp AS exp_diff
ORDER BY exp_diff ASC
LIMIT 5

User Query:
{query}
""")

# --- Natural language answer generation prompt ---
qa_generation_prompt = PromptTemplate(
    input_variables=["context", "question"],  
    template="""
    You are an assistant that takes the results
    from a Neo4j Cypher query and forms a human-readable response. The
    query results section contains the results of a Cypher query that was
    generated based on a users natural language question.

    Query Results:
    {context}

    User Query:
    {question}

    Guidelines:
    - Use only the query results; do not invent information.
    - If results are empty, say: "I don't have data to answer that."
    - Present key insights (e.g., top jobs, best transitions, skill overlaps, experience differences).
    - Keep tone concise, friendly, and data-driven.
    - If listing multiple items, format them clearly, by weight.
    - Do not list the similarity weights, unless asked to. 
    """
)

# --- Build the QA Chain ---
career_cypher_chain = GraphCypherQAChain.from_llm(
    cypher_llm=ChatOpenAI(model=CAREER_CYPHER_MODEL, temperature=0),
    qa_llm=ChatOpenAI(model=CAREER_QA_MODEL, temperature=0),
    graph=graph,
    verbose=True,
    qa_prompt=qa_generation_prompt,
    cypher_prompt=cypher_generation_prompt,
    validate_cypher=True,
    allow_dangerous_requests=True,
    top_k=50,
)

print("✅ Career Skill Graph QA Chain initialized successfully.")

# # --- Example query test ---
# if __name__ == "__main__":
#     query = "Which jobs are most similar to Developer, back-end?"
#     result = career_cypher_chain.invoke({"query": query})
    
#     print("\n🧠 AI Career Advisor:")
#     print(result.get("result", result))

