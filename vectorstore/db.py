import hashlib
import os

from langchain_community.vectorstores import FAISS

from utils.chunking import chunk_documents
from utils.data_loader import load_pdf, load_url
from utils.embeddings import get_embeddings

_DB_CACHE = {}


def _normalize_source_value(source_value):
    return (source_value or "").strip()


def _source_cache_key(source_type, source_value):
    normalized_value = _normalize_source_value(source_value)
    digest = hashlib.sha256(f"{source_type}:{normalized_value}".encode("utf-8")).hexdigest()[:16]
    return f"{source_type}_{digest}"


def _load_documents(source_type, source_value):
    if source_type == "pdf":
        return load_pdf(source_value)
    if source_type == "url":
        return load_url(source_value)
    raise ValueError("Invalid source type. Supported types are 'pdf' and 'url'.")


def create_vector_db(source_type, source_value, use_cache=True):
    source_value = _normalize_source_value(source_value)
    if not source_value:
        raise ValueError("Source value cannot be empty.")

    key = _source_cache_key(source_type, source_value)
    if use_cache and key in _DB_CACHE:
        return _DB_CACHE[key]

    embeddings = get_embeddings()
    cache_dir = os.path.join(".cache", "vectorstore", key)
    index_file = os.path.join(cache_dir, "index.faiss")

    if use_cache and os.path.exists(index_file):
        try:
            db = FAISS.load_local(
                cache_dir,
                embeddings,
                allow_dangerous_deserialization=True,
            )
            _DB_CACHE[key] = db
            return db
        except Exception:
            pass

    documents = _load_documents(source_type, source_value)
    if not documents:
        raise ValueError(f"No documents loaded for source: {source_type}='{source_value}'")

    chunks = chunk_documents(documents)
    if not chunks:
        raise ValueError("No chunks generated from loaded documents.")

    try:
        db = FAISS.from_documents(chunks, embeddings)
    except Exception as exc:
        raise RuntimeError(f"Failed to create vector database: {exc}") from exc

    if use_cache:
        os.makedirs(cache_dir, exist_ok=True)
        db.save_local(cache_dir)
        _DB_CACHE[key] = db

    return db


def get_retriever(source_type, source_value, use_cache=True, k=4):
    db = create_vector_db(source_type, source_value, use_cache=use_cache)
    return db.as_retriever(search_kwargs={"k": k})
