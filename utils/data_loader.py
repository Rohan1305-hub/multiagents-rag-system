import re

import requests
from bs4 import BeautifulSoup
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


def _normalize_text(text):
    text = text or ""
    text = re.sub(r"\[\d+\]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_pdf(file_path):
    try:
        loader = PyPDFLoader(file_path)
        documents = loader.load()
    except FileNotFoundError as exc:
        raise ValueError(f"PDF file not found: {file_path}") from exc
    except Exception as exc:
        raise RuntimeError(f"Unable to load PDF from '{file_path}': {exc}") from exc

    if not documents:
        raise ValueError(f"No readable content found in PDF: {file_path}")

    cleaned_documents = []
    for page_number, doc in enumerate(documents, start=1):
        content = _normalize_text(getattr(doc, "page_content", ""))
        if not content:
            continue

        metadata = dict(getattr(doc, "metadata", {}) or {})
        metadata["source_type"] = "pdf"
        metadata["source"] = file_path
        metadata["page"] = metadata.get("page", page_number)

        cleaned_documents.append(
            Document(page_content=content, metadata=metadata)
        )

    if not cleaned_documents:
        raise ValueError(f"No usable text extracted from PDF: {file_path}")

    return cleaned_documents


def load_url(url):
    headers = {
        "User-Agent": "Mozilla/5.0"
    }

    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
    except requests.exceptions.MissingSchema as exc:
        raise ValueError(f"Invalid URL format: {url}") from exc
    except requests.exceptions.InvalidURL as exc:
        raise ValueError(f"Invalid URL: {url}") from exc
    except requests.exceptions.RequestException as exc:
        raise RuntimeError(f"Failed to fetch URL '{url}': {exc}") from exc

    soup = BeautifulSoup(response.text, "html.parser")

    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.extract()

    text = soup.get_text(separator=" ")
    text = _normalize_text(text)

    if not text:
        raise ValueError(f"No readable text extracted from URL: {url}")

    return [
        Document(
            page_content=text,
            metadata={
                "source_type": "url",
                "source": url,
            },
        )
    ]


def load_text(text, source_name="user_input"):
    cleaned_text = _normalize_text(text)
    if not cleaned_text:
        raise ValueError("Input text is empty.")

    return [
        Document(
            page_content=cleaned_text,
            metadata={
                "source_type": "text",
                "source": source_name,
            },
        )
    ]
