import os
from chains.career_recommend_chain import career_cypher_chain 
from chains.course_vector_chain import course_vector_chain

from langchain import hub
from langchain.agents import AgentExecutor, Tool, create_openai_functions_agent
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

CAREER_AGENT_MODEL = os.getenv("CAREER_AGENT_MODEL")

# System prompt
career_agent_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a career navigation assistant.
    You answer questions about skills, career paths, and online courses.
    Use the provided tools when necessary."""),
    MessagesPlaceholder(variable_name="chat_history", optional=True),
    ("user", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])


# Wrapper functions to handle tool invocation properly
def query_graph(query: str) -> str:
    """Wrapper for career_cypher_chain that handles input format."""
    try:
        result = career_cypher_chain.invoke({"query": query})
        return result.get("result", str(result))
    except Exception as e:
        return f"Error querying graph: {str(e)}"


def query_courses(query: str) -> str:
    """Wrapper for course_vector_chain that handles input format."""
    try:
        result = course_vector_chain.invoke({"query": query})
        return result.get("result", str(result))
    except Exception as e:
        return f"Error finding courses: {str(e)}"


# Define tools
tools = [
    Tool(
        name="Graph",
        func=query_graph,  # Use wrapper function
        description="""Useful for answering questions about:
        - Which jobs use specific skills (e.g., "What jobs use Python?")
        - Skills required for jobs (e.g., "What skills does a Data Scientist need?")
        - Salaries or work experience for jobs (e.g., "What is the median salary for Mobile Developers?")
        - Languages, databases, platforms used by jobs
        Pass the user query directly as a string."""
    ),
    Tool(
        name="Courses",
        func=query_courses,  # Use wrapper function
        description="""Useful for recommending Coursera courses to learn specific skills.
        Use when users ask about:
        - Learning specific technologies (e.g., "courses for Kubernetes")
        - Skill development (e.g., "how to learn machine learning")
        - Course recommendations (e.g., "courses about CNNs")
        Pass the skill or topic as a string."""
    ),
]

# Chat model
chat_model = ChatOpenAI(
    model=CAREER_AGENT_MODEL,
    temperature=0,
)
 
# Create agent
career_rag_agent = create_openai_functions_agent(
    llm=chat_model,
    prompt=career_agent_prompt,
    tools=tools,
)

# Executor
career_rag_agent_executor = AgentExecutor(
    agent=career_rag_agent,
    tools=tools,
    return_intermediate_steps=True,
    verbose=True,
)