from agents.career_rag_agent import career_rag_agent_executor
from models.career_rag_query import CareerQueryInput, CareerQueryOutput
from utils.async_utils import async_retry

from fastapi import FastAPI

app = FastAPI(
    title="Career Chatbot",
    description="Endpoints for a career graph RAG chatbot",
)


@async_retry(max_retries=10, delay=1)
async def invoke_agent_with_retry(query: str):
    """Retry the agent if a tool fails to run."""
    return await career_rag_agent_executor.ainvoke({"input": query})


@app.get("/")
async def get_status():
    return {"status": "running"}


@app.post("/career-rag-agent")  # ← FIXED: was /hospital-rag-agent
async def query_career_agent(  # ← FIXED: was query_hospital_agent
    query: CareerQueryInput,
) -> CareerQueryOutput:
    query_response = await invoke_agent_with_retry(query.text)
    query_response["intermediate_steps"] = [
        str(s) for s in query_response["intermediate_steps"]
    ]
    return query_response

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)