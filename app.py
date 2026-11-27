
import os
import streamlit as st

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage
)

# Load environment variables
load_dotenv()

# Get API key from .env
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Streamlit page configuration
st.set_page_config(
    page_title="Qwen AI Chatbot",
    page_icon="🤖",
    layout="centered"
)

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar
with st.sidebar:

    st.title("🤖 Qwen AI Chatbot")

    st.write("Powered by Groq + LangChain")

    st.divider()

    st.markdown("### Model Information")
    st.write("**Model:** Qwen 3.8 27B")
    st.write("**Provider:** Groq")
    
    st.divider()

    # Clear chat button
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.caption("Built using Python and Streamlit.")

# Main application
st.title("💬 Qwen AI Chatbot")

st.write(
    "Hello! I am your AI assistant. "
    "Ask me anything."
)

# Check API key
if not GROQ_API_KEY:
    st.error(
        "GROQ_API_KEY not found! "
        "Please add your API key to the .env file."
    )
    st.stop()

# Initialize Groq Chat Model
@st.cache_resource
def get_chat_model():

    return ChatGroq(
        model="qwen/qwen3.8-27b",
        groq_api_key=GROQ_API_KEY,
        temperature=0.7,
        max_tokens=2048
    )

llm = get_chat_model()

# Display previous conversation
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
user_input = st.chat_input("Type your message here...")

if user_input:

    # Save user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    # Display user message
    with st.chat_message("user"):
        st.markdown(user_input)

    try:

        # Prepare conversation history
        chat_history = [
            SystemMessage(
                content=(
                    "You are a helpful, friendly AI assistant. "
                    "Answer questions clearly and accurately. "
                    "Use simple language when possible."
                )
            )
        ]

        for message in st.session_state.messages:

            if message["role"] == "user":

                chat_history.append(
                    HumanMessage(content=message["content"])
                )

            elif message["role"] == "assistant":

                chat_history.append(
                    AIMessage(content=message["content"])
                )

        # Generate AI response
        with st.chat_message("assistant"):

            with st.spinner("Qwen is thinking..."):

                response = llm.invoke(chat_history)

                ai_response = response.content

                st.markdown(ai_response)

        # Save AI response
        st.session_state.messages.append({
            "role": "assistant",
            "content": ai_response
        })

    except Exception as e:

        st.error(f"Error: {str(e)}")
