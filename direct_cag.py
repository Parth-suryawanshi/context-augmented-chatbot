import os
import io
import json
from typing import Any

from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
from docx import Document


load_dotenv(override=True)


GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "30000"))

DATA_DIR = "data"
CONTEXT_FILE = os.path.join(DATA_DIR, "document_context.json")
CACHE_FILE = os.path.join(DATA_DIR, "answer_cache.json")


if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing in .env file.")


client = Groq(api_key=GROQ_API_KEY)


def ensure_data_dir() -> None:
    """
    Creates data folder if it does not exist.
    """
    os.makedirs(DATA_DIR, exist_ok=True)


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extracts text from PDF file.
    """
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = []

    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text)

    return "\n".join(pages)


def extract_text_from_docx(file_bytes: bytes) -> str:
    """
    Extracts text from DOCX file.
    """
    document = Document(io.BytesIO(file_bytes))
    paragraphs = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            paragraphs.append(text)

    return "\n".join(paragraphs)


def extract_text_from_txt(file_bytes: bytes) -> str:
    """
    Extracts text from TXT file.
    """
    try:
        return file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return file_bytes.decode("latin-1")


def extract_text(file_name: str, file_bytes: bytes) -> str:
    """
    Extracts text from PDF, DOCX, or TXT.
    """
    lower_name = file_name.lower()

    if lower_name.endswith(".pdf"):
        return extract_text_from_pdf(file_bytes)

    if lower_name.endswith(".docx"):
        return extract_text_from_docx(file_bytes)

    if lower_name.endswith(".txt"):
        return extract_text_from_txt(file_bytes)

    raise ValueError("Only PDF, DOCX, and TXT files are supported.")


def save_document_context(file_name: str, text: str) -> dict[str, Any]:
    """
    Stores extracted document context directly in JSON file.
    This is Direct CAG storage.
    """
    ensure_data_dir()

    context_data = {
        "file_name": file_name,
        "context": text,
        "total_characters": len(text),
    }

    with open(CONTEXT_FILE, "w", encoding="utf-8") as file:
        json.dump(context_data, file, indent=4, ensure_ascii=False)

    return context_data


def load_document_context() -> dict[str, Any] | None:
    """
    Loads stored document context.
    """
    if not os.path.exists(CONTEXT_FILE):
        return None

    with open(CONTEXT_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def clear_document_context() -> None:
    """
    Clears stored document context and cache.
    """
    if os.path.exists(CONTEXT_FILE):
        os.remove(CONTEXT_FILE)

    if os.path.exists(CACHE_FILE):
        os.remove(CACHE_FILE)


def ingest_document(file_name: str, file_bytes: bytes) -> dict[str, Any]:
    """
    Main document processing function.

    1. Extract text
    2. Store full context directly
    """
    text = extract_text(file_name, file_bytes)

    if not text.strip():
        raise ValueError("No readable text found in this document.")

    context_data = save_document_context(file_name, text)

    return {
        "message": "Document context stored successfully.",
        "file_name": context_data["file_name"],
        "total_characters": context_data["total_characters"],
    }


def load_cache() -> dict[str, str]:
    """
    Loads question-answer cache.
    """
    ensure_data_dir()

    if not os.path.exists(CACHE_FILE):
        return {}

    try:
        with open(CACHE_FILE, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception:
        return {}


def save_cache(cache: dict[str, str]) -> None:
    """
    Saves question-answer cache.
    """
    ensure_data_dir()

    with open(CACHE_FILE, "w", encoding="utf-8") as file:
        json.dump(cache, file, indent=4, ensure_ascii=False)


def normalize_question(question: str) -> str:
    """
    Normalizes question for simple exact cache matching.
    """
    return question.strip().lower()


def call_groq(prompt: str) -> str:
    """
    Calls Groq model.
    """
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        temperature=0.2,
        max_completion_tokens=1024,
    )

    return response.choices[0].message.content.strip()


def ask_direct_cag(question: str) -> dict[str, Any]:
    """
    Direct CAG answer pipeline.

    1. Load stored document context
    2. Check answer cache
    3. Send full context + question to Groq
    4. Save answer in cache
    """
    question = question.strip()

    if not question:
        return {
            "answer": "Please ask a valid question.",
            "source": "error",
        }

    context_data = load_document_context()

    if not context_data:
        return {
            "answer": "No document context found. Please upload and process a document first.",
            "source": "error",
        }

    file_name = context_data.get("file_name", "uploaded document")
    full_context = context_data.get("context", "")

    if not full_context.strip():
        return {
            "answer": "Stored document context is empty.",
            "source": "error",
        }

    cache = load_cache()
    cache_key = f"{file_name}::{normalize_question(question)}"

    if cache_key in cache:
        return {
            "answer": cache[cache_key],
            "source": "cache",
            "file_name": file_name,
        }

    limited_context = full_context[:MAX_CONTEXT_CHARS]

    prompt = f"""
You are a helpful Direct CAG document assistant.

Use only the provided document context to answer the question.
If the answer is not available in the context, say:
"I don't know based on the uploaded document."

Document name:
{file_name}

Document context:
{limited_context}

Question:
{question}

Answer:
"""

    answer = call_groq(prompt)

    cache[cache_key] = answer
    save_cache(cache)

    return {
        "answer": answer,
        "source": "llm",
        "file_name": file_name,
        "context_characters_used": len(limited_context),
        "total_context_characters": len(full_context),
    }