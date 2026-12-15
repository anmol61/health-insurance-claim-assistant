import os
from dotenv import load_dotenv

load_dotenv()

AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY", "")
AZURE_OPENAI_MODEL = os.getenv("AZURE_OPENAI_MODEL", "openai.gpt-5.4")
AZURE_OPENAI_EMBEDDING_MODEL = os.getenv("AZURE_OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")

DOCUMENTS_DIR = os.path.join(os.path.dirname(__file__), "documents")
VECTOR_STORE_DIR = os.path.join(os.path.dirname(__file__), "vector_store")

CHUNK_SIZE = 800
CHUNK_OVERLAP = 200
TOP_K = 5
