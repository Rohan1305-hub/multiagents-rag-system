from langchain_core.documents import Document

from agents.verification_agent import verification_agent


def test_verification_agent_high_confidence_for_grounded_answer():
    docs = [Document(page_content="Python is a popular programming language.")]
    answer = "Final Answer:\nPython is a popular programming language."

    result = verification_agent("What is Python?", answer, docs)

    assert result["confidence"] >= 0.65
    assert "Highly Verified" in result["status"]


def test_verification_agent_low_confidence_for_unsupported_answer():
    docs = [Document(page_content="Python is a popular programming language.")]
    answer = "Final Answer:\nPython was invented in 1800."

    result = verification_agent("What is Python?", answer, docs)

    assert result["confidence"] < 0.65
