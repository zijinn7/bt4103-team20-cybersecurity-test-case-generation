import os
from dotenv import load_dotenv
from langchain import hub
from langchain.agents import AgentExecutor, Tool, create_openai_functions_agent
from langchain_openai import ChatOpenAI

import sys
from pathlib import Path

# Add the src directory to Python path
sys.path.append(str(Path(__file__).parent.parent))

# --- Custom imports (make sure these modules exist) ---
from chains.career_cypher_chain import career_cypher_chain
from chains.course_chain import qa_chain

# --- Load environment variables ---
load_dotenv()
CAREER_AGENT_MODEL = os.getenv("CAREER_AGENT_MODEL")

# --- Load the latest standard prompt from LangChain Hub ---
career_agent_prompt = hub.pull("hwchase17/openai-functions-agent")

# --- Wrapper functions to ensure correct input format ---
def graph_chain_wrapper(query: str) -> str:
    """Wrapper to format input for career_cypher_chain"""
    result = career_cypher_chain.invoke({"query": query})
    return result.get("result", str(result))

def course_chain_wrapper(query: str) -> str:
    """Wrapper to format input for qa_chain"""
    result = qa_chain.invoke({"query": query})
    # RetrievalQA returns different formats depending on version
    if isinstance(result, dict):
        return result.get("result", str(result))
    return str(result)

# --- Define tools ---
tools = [
    Tool(
        name="CourseRecommendations",
        func=course_chain_wrapper,
        description=(
            "Useful for recommending courses or learning resources based on skills, "
            "topics, or career goals. Use this when users ask about courses, tutorials, "
            "learning paths, or educational content. Input should be the user's question as a string."
        ),
    ),
    Tool(
        name="CareerGraph",
        func=graph_chain_wrapper,
        description=(
            "Useful for answering questions about career paths, job transitions, "
            "salary comparisons, required experience, skill requirements, or job similarities. "
            "Use this for structured queries about career data and job relationships. "
            "Input should be the user's question as a string."
        ),
    ),
]

# --- Initialize model ---
chat_model = ChatOpenAI(
    model=CAREER_AGENT_MODEL,
    temperature=0,
)

# --- Create OpenAI function-calling agent ---
career_rag_agent = create_openai_functions_agent(
    llm=chat_model,
    prompt=career_agent_prompt,
    tools=tools,
)

# --- Wrap the agent in an executor for orchestration and debugging ---
career_rag_agent_executor = AgentExecutor(
    agent=career_rag_agent,
    tools=tools,
    return_intermediate_steps=True,
    verbose=True,
)

# # --- Test the agent ---
# if __name__ == "__main__":
#     test_query = "Which jobs are most similar to Developer, back-end?"
#     result = career_rag_agent_executor.invoke({"input": test_query})
    
#     print("\n🤖 Agent Response:")
#     print(result.get("output", result))