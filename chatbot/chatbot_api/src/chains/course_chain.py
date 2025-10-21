import os
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_postgres import PGVector
from langchain.chains import RetrievalQA
from langchain.prompts import (
    PromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
    ChatPromptTemplate,
)
from supabase import create_client
from dotenv import load_dotenv

load_dotenv()

# --- Load environment variables ---
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
CAREER_QA_MODEL = os.getenv("CAREER_AGENT_MODEL")
SUPABASE_CONNECTION_STRING = "postgresql://postgres:eQGgiiXM2xo2Q90k@db.bgiaojnygohtleloqmnn.supabase.co:5432/postgres"

# --- Initialize Supabase client ---
supabase_client = create_client(SUPABASE_URL, SUPABASE_KEY)

# --- Set up embedding model ---
embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)

# --- Connect to Supabase vector store ---
supabase_vector_store = PGVector(
    connection=SUPABASE_CONNECTION_STRING,  # Changed: connection_string -> connection
    embeddings=embeddings,                   # Changed: embedding -> embeddings
    collection_name="course_embeddings",     # Changed: table_name -> collection_name
)


# --- Define prompt template ---
course_template = """You are a course recommender system.
Use the following course information to answer the user's query.
List the most relevant courses with their URLs. If no relevant course is found, say you don't know.

{context}
"""

system_prompt = SystemMessagePromptTemplate(
    prompt=PromptTemplate(input_variables=["context"], template=course_template)
)
human_prompt = HumanMessagePromptTemplate(
    prompt=PromptTemplate(input_variables=["question"], template="{question}")
)
review_prompt = ChatPromptTemplate.from_messages([system_prompt, human_prompt])

# --- Build RetrievalQA chain ---
qa_chain = RetrievalQA.from_chain_type(
    llm=ChatOpenAI(model=CAREER_QA_MODEL, temperature=0),
    chain_type="stuff",
    retriever=supabase_vector_store.as_retriever(k=5),
)
qa_chain.combine_documents_chain.llm_chain.prompt = review_prompt

print("✅ Course Recommender Chain initialized successfully.")

# # example
# if __name__ == "__main__":
#     query = "What are some good Python beginner courses?"
#     result = qa_chain.invoke(query)
#     print("\n📚 Course Recommendations:")
#     print(result)
