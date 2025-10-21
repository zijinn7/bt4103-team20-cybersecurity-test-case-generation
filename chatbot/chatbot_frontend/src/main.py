"""
Streamlit frontend for Hospital RAG Chatbot
Updated for modern Streamlit (2025)
"""
import os
import streamlit as st
import httpx
from dotenv import load_dotenv
import asyncio
from typing import Optional

load_dotenv()

# Configuration
CHATBOT_URL = os.getenv("CHATBOT_URL", "http://localhost:8000/career-rag-agent")
TIMEOUT = 120.0  # Increased timeout for complex queries

# Page config
st.set_page_config(
    page_title="Career Chatbot",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .user-message {
        background-color: #e3f2fd;
    }
    .assistant-message {
        background-color: #f5f5f5;
    }
    </style>
""", unsafe_allow_html=True)


def initialize_session_state():
    """Initialize session state variables"""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "session_id" not in st.session_state:
        st.session_state.session_id = "default"


async def query_chatbot_async(text: str, session_id: str) -> Optional[dict]:
    """
    Async function to query the chatbot API
    
    Args:
        text: User's question
        session_id: Session identifier
        
    Returns:
        Response from the API or None if error
    """
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        try:
            response = await client.post(
                CHATBOT_URL,
                json={"text": text, "session_id": session_id}
            )
            response.raise_for_status()
            return response.json()
        except httpx.TimeoutException:
            st.error("⏱️ Request timed out. Please try again with a simpler question.")
            return None
        except httpx.HTTPStatusError as e:
            st.error(f"❌ Error: {e.response.status_code} - {e.response.text}")
            return None
        except Exception as e:
            st.error(f"❌ Unexpected error: {str(e)}")
            return None


def query_chatbot(text: str, session_id: str) -> Optional[dict]:
    """
    Synchronous wrapper for async chatbot query
    
    Args:
        text: User's question
        session_id: Session identifier
        
    Returns:
        Response from the API or None if error
    """
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(query_chatbot_async(text, session_id))
    finally:
        loop.close()


def display_chat_history():
    """Display chat message history"""
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


def main():
    """Main application"""
    initialize_session_state()
    
    # Header
    st.markdown('<div class="main-header">Career Chatbot</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Ask questions about careers, skills and langauges or courses</div>', 
        unsafe_allow_html=True
    )
    
    # Sidebar
    with st.sidebar:
        st.header("ℹ️ About")
        st.markdown("""
        This chatbot can help you with:
        
        **Career Information** 
        - Skills and Languages required
        - Salaries
        - Work Experience
        
        **Online Courses** 
        - From Coursera, Datacamo etc.
        """)
        
        st.divider()
        
        st.header("💡 Example Questions")
        example_questions = [
            "What are the skills needed to be a data scientist?",
        ]
        
        for question in example_questions:
            if st.button(question, key=question, use_container_width=True):
                st.session_state.current_question = question
        
        st.divider()
        
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    
    # Display chat history
    display_chat_history()
    
    # Handle example question click
    if "current_question" in st.session_state:
        user_input = st.session_state.current_question
        del st.session_state.current_question
    else:
        user_input = st.chat_input("Ask a question about careers...")
    
    # Process user input
    if user_input:
        # Add user message to chat
        st.session_state.messages.append({"role": "user", "content": user_input})
        
        with st.chat_message("user"):
            st.markdown(user_input)
        
        # Get bot response
        with st.chat_message("assistant"):
            with st.spinner("🤔 Thinking..."):
                response_data = query_chatbot(user_input, st.session_state.session_id)
                
                if response_data:
                    bot_response = response_data.get("output", "I apologize, but I couldn't generate a response.")  # ✅ Changed to "output"
                    st.markdown(bot_response)
                    
                    # Add assistant message to chat
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": bot_response
                    })
                    
                    # Show intermediate steps in expander if available
                    if response_data.get("intermediate_steps"):
                        with st.expander("🔍 View reasoning steps"):
                            st.json(response_data["intermediate_steps"])
                else:
                    error_msg = "I'm having trouble connecting to the server. Please try again."
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_msg
                    })


if __name__ == "__main__":
    main()