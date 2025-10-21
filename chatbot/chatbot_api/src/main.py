from fastapi import FastAPI

from agents.career_rag_agent import career_rag_agent_executor
from models.career_rag_query import CareerQueryInput, CareerQueryOutput
from utils.async_utils import async_retry

# --- FastAPI App Metadata ---
app = FastAPI(
    title="Career Chatbot",
    description="Endpoints for a career RAG chatbot",
    version="1.1.0",
)


# --- Retry Wrapper for Stability ---
@async_retry(max_retries=10, delay=1)
async def invoke_agent_with_retry(query: str):
    """
    Retry the agent call if any tool fails to execute.
    Helps handle intermittent API/network errors gracefully.
    """
    return await career_rag_agent_executor.ainvoke({"input": query})


# --- Health Check Endpoint ---
@app.get("/", tags=["Status"])
async def get_status():
    """
    Basic health check to verify server status.
    """
    return {"status": "running"}


# --- Main RAG Endpoint ---
@app.post("/career-rag-agent", response_model=CareerQueryOutput, tags=["Chatbot"])
async def query_career_agent(query: CareerQueryInput):
    """
    Endpoint to query the career RAG agent.
    Uses retry logic to ensure stable responses even under temporary failures.
    """
    query_response = await invoke_agent_with_retry(query.text)

    # Ensure intermediate steps (if present) are JSON-serializable
    intermediate_steps = []
    if "intermediate_steps" in query_response:
        intermediate_steps = [
            str(step) for step in query_response["intermediate_steps"]
        ]

    # Return in the format expected by CareerQueryOutput
    return CareerQueryOutput(
        input=query.text,  # ✅ Add the original input
        output=query_response.get("output", "No response generated"),  # ✅ Use "output" not "response"
        intermediate_steps=intermediate_steps
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)