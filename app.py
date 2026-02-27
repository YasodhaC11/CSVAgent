import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_experimental.agents import create_csv_agent
import os
from dotenv import load_dotenv
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    st.error("OpenAI API key not found. Please add it in Space Settings → Variables and secrets.")
    st.stop()

st.set_page_config(page_title="AI Assistant ", page_icon=":robot:")
st.title("AI Assistant :wave:")

with st.sidebar:
  st.sidebar.title("Your File :page_with_curl:")
  input_csv=st.file_uploader("Upload a CSV file here", type=["csv"],accept_multiple_files=True)

if input_csv:
    user_question=st.text_input("Ask a question on your data")
    agent = create_csv_agent(
          ChatOpenAI(openai_api_key=api_key),
          [f for f in input_csv],
          agent_type="zero-shot-react-description",  # ← key line
          verbose=True,
          allow_dangerous_code=True,
          handle_parsing_errors=True,
          max_iterations=25,max_execution_time=60)

    result=agent.invoke(user_question)
    st.write(result["output"])