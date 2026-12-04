import os
from pathlib import Path

from dotenv import load_dotenv

# Repo root, so every path works no matter which folder you run from
ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

MODEL_PATH = str(ROOT / "models" / "model.joblib")
CHROMA_PATH = str(ROOT / "chroma_db")
PREPROCESSOR_PATH = str(ROOT / "data" / "output" / "preprocessor.joblib")
DOCS_DIR = str(ROOT / "docs")
COLLECTION_NAME = "diabetes_docs"
MAX_ITERATIONS = 5


def get_llm():
    provider = os.getenv("LLM_PROVIDER", "gemini")
    if provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model="openai/gpt-oss-120b", temperature=0)
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)