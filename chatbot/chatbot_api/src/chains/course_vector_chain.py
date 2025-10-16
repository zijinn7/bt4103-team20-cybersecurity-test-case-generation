import os
from dotenv import load_dotenv
from langchain.chains import RetrievalQA
from langchain.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    PromptTemplate,
    SystemMessagePromptTemplate,
)
from langchain_community.vectorstores import Neo4jVector
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# Load .env for keys + Neo4j creds
load_dotenv()

# ---------------------------
# 1. Connect to Neo4j Vector Index
# ---------------------------
neo4j_vector_index = Neo4jVector.from_existing_graph(
    embedding=OpenAIEmbeddings(),
    url=os.getenv("NEO4J_URI"),
    username=os.getenv("NEO4J_USERNAME"),
    password=os.getenv("NEO4J_PASSWORD"),
    index_name="coursera_courses",    # must match what you set in embed_coursera.py
    node_label="Course",
    text_node_properties=["title"],
    embedding_node_property="embedding",
)

retriever = neo4j_vector_index.as_retriever(k=5)

# ---------------------------
# 2. Prompt Setup
# ---------------------------
system_template = """You are a career assistant chatbot.
You answer user questions by recommending Coursera courses.
Only use the given context from the vector store.
If the context does not contain the answer, say you don't know.
Be as clear and concise as possible.
Provide the corresponding url link for each course.
Context:
{context}
"""

system_prompt = SystemMessagePromptTemplate(
    prompt=PromptTemplate(input_variables=["context"], template=system_template)
)

human_prompt = HumanMessagePromptTemplate(
    prompt=PromptTemplate(input_variables=["question"], template="{question}")
)

chat_prompt = ChatPromptTemplate(
    input_variables=["context", "question"],
    messages=[system_prompt, human_prompt],
)

# ---------------------------
# 3. RetrievalQA Setup
# ---------------------------
qa_chain = RetrievalQA.from_chain_type(
    llm=ChatOpenAI(model="gpt-3.5-turbo-0125", temperature=0),
    retriever=retriever,
    chain_type="stuff",
)

# Replace default prompt with our custom one
qa_chain.combine_documents_chain.llm_chain.prompt = chat_prompt

course_vector_chain = qa_chain
