from langchain_core.documents import Document

from utils.chunking import chunk_documents


def test_chunk_documents_returns_multiple_chunks_for_long_input():
    content = "A" * 1200
    docs = [Document(page_content=content)]

    chunks = chunk_documents(docs)

    assert len(chunks) >= 2
    assert all(hasattr(chunk, "page_content") for chunk in chunks)
    assert all(chunk.page_content for chunk in chunks)


def test_chunk_documents_returns_empty_list_for_empty_input():
    assert chunk_documents([]) == []


def test_chunk_documents_adds_chunk_ids():
    content = "B" * 1200
    docs = [Document(page_content=content)]

    chunks = chunk_documents(docs)

    assert len(chunks) >= 2
    assert [chunk.metadata["chunk_id"] for chunk in chunks] == list(range(1, len(chunks) + 1))
