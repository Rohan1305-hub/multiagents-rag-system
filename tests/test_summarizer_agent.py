from langchain_core.documents import Document

from agents.summarizer_agent import summarizer_agent


def test_summarizer_agent_includes_evidence_section():
    docs = [
        Document(page_content="Python is used for data science and automation."),
        Document(page_content="Data science workflows often include model evaluation."),
    ]

    summary = summarizer_agent("data science", docs)

    assert "Summary:" in summary
    assert "Evidence:" in summary
    assert "[1]" in summary
    assert "data science" in summary.lower()


def test_summarizer_agent_handles_empty_docs():
    summary = summarizer_agent("data science", [])

    assert summary == "Summary:\nNo content available to summarize."
