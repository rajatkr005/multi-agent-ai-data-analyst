from dotenv import load_dotenv
load_dotenv()
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI

def get_llm():
    # return ChatGroq(model = "openai/gpt-oss-20b")
    return ChatGoogleGenerativeAI(model = "gemini-3.5-flash-lite")


    