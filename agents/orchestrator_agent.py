import re
import time

from agents.retrieval_agent import retrieval_agent, format_docs
from utils.chain import (
    build_generation_chain,
    build_summary_chain,
    build_verification_chain,
)


def _is_weak_answer(answer):
    answer_l = (answer or "").strip().lower()
    weak_patterns = [
        "i could not",
        "could not find",
        "could not extract",
        "not enough information",
        "try a more specific query",
        "provide a better source",
        "llm unavailable",
    ]
    return (not answer_l) or any(pattern in answer_l for pattern in weak_patterns)


def _safe_summary(summary, context):
    summary = (summary or "").strip()
    if summary:
        return summary

    context = (context or "").strip()
    if not context:
        return "No content available to summarize."

    sentences = re.split(r"(?<=[.!?])\s+", context)
    cleaned = [sentence.strip() for sentence in sentences if sentence.strip()]
    return " ".join(cleaned[:2]) if cleaned else "No content available to summarize."


def _safe_answer(answer):
    answer = (answer or "").strip()
    if answer:
        return answer
    return "I could not verify the answer from the retrieved context."


def _parse_verification_result(answer, verification_text):
    verification_text = (verification_text or "").strip()
    verification_l = verification_text.lower()
    answer_l = (answer or "").strip().lower()

    strong_supported_patterns = [
        "fully supported",
        "highly verified",
        "well supported",
        "clearly supported",
        "supported by the provided context",
        "supported by the context",
        "grounded in the provided context",
        "the answer is supported",
        "the answer is fully supported",
        "the context explicitly",
        "the context clearly states",
        "the context defines",
        "the context confirms",
        "accurately reflects the information in the provided context",
    ]

    partial_supported_patterns = [
        "partially supported",
        "partially verified",
        "somewhat supported",
        "supported in part",
        "only partially supported",
        "partially grounded",
    ]

    not_supported_patterns = [
        "not supported",
        "not verified",
        "unsupported",
        "not grounded",
        "cannot be verified",
        "could not be verified",
        "not enough evidence",
        "insufficient evidence",
        "does not contain",
        "does not explicitly state",
        "is not mentioned in the context",
        "not found in the provided context",
    ]

    status = "Unclear"
    confidence = 0.4

    if not answer_l:
        status = "Not Verified"
        confidence = 0.0
    elif any(pattern in verification_l for pattern in not_supported_patterns):
        status = "Not Verified"
        confidence = 0.2
    elif any(pattern in verification_l for pattern in partial_supported_patterns):
        status = "Partially Verified"
        confidence = 0.6
    elif any(pattern in verification_l for pattern in strong_supported_patterns):
        status = "Verified"
        confidence = 0.9

    confidence_match = re.search(
        r"confidence\s*[:=-]?\s*(0(?:\.\d+)?|1(?:\.0+)?)",
        verification_l,
    )
    if confidence_match:
        try:
            parsed_confidence = float(confidence_match.group(1))
            if status == "Not Verified":
                confidence = min(parsed_confidence, 0.2)
            elif status == "Partially Verified":
                confidence = min(max(parsed_confidence, 0.3), 0.75)
            elif status == "Verified":
                confidence = max(parsed_confidence, 0.75)
            else:
                confidence = parsed_confidence
        except ValueError:
            pass

    if not verification_text:
        verification_text = "Verification unavailable."

    return {
        "answer": answer,
        "status": status,
        "confidence": confidence,
        "verification": verification_text,
    }


def orchestrator_agent(query, source_type, source_value):
    print("\n[Orchestrator] Starting pipeline...\n")
    start = time.perf_counter()

    summary_chain = build_summary_chain()
    verification_chain = build_verification_chain()
    generation_chain = build_generation_chain(source_type, source_value, k=3)

    metrics = {
        "retrieval_ms": 0.0,
        "summary_ms": 0.0,
        "generation_ms": 0.0,
        "verification_ms": 0.0,
        "retrieved_chunks": 0,
        "retries": 0,
    }

    try:
        retrieval_start = time.perf_counter()
        docs = retrieval_agent(query, source_type, source_value)
        metrics["retrieval_ms"] += (time.perf_counter() - retrieval_start) * 1000
        metrics["retrieved_chunks"] = len(docs)
        context = format_docs(docs)

        if not docs or not context.strip():
            return {
                "answer": "I could not find relevant information in the source.",
                "status": "Not Verified",
                "confidence": 0.0,
                "verification": "No supporting context was retrieved.",
                "summary": "No content available to summarize.",
                "metrics": {
                    "retrieval_ms": round(metrics["retrieval_ms"], 2),
                    "summary_ms": 0.0,
                    "generation_ms": 0.0,
                    "verification_ms": 0.0,
                    "total_ms": round((time.perf_counter() - start) * 1000, 2),
                    "retrieved_chunks": 0,
                    "retries": 0,
                },
            }
    except Exception as exc:
        return {"error": f"Retrieval failed: {type(exc).__name__}: {repr(exc)}"}

    try:
        summary_start = time.perf_counter()
        summary = summary_chain.invoke({"context": context})
        summary = _safe_summary(summary, context)
        metrics["summary_ms"] += (time.perf_counter() - summary_start) * 1000

        generation_start = time.perf_counter()
        answer = generation_chain.invoke({"question": query})
        answer = _safe_answer(answer)
        metrics["generation_ms"] += (time.perf_counter() - generation_start) * 1000

        verification_start = time.perf_counter()
        verification_text = verification_chain.invoke({
            "question": query,
            "answer": answer,
            "context": context,
        })
        result = _parse_verification_result(answer, verification_text)
        metrics["verification_ms"] += (time.perf_counter() - verification_start) * 1000
    except Exception as exc:
        return {"error": f"Pipeline execution failed: {type(exc).__name__}: {repr(exc)}"}

    if result["confidence"] < 0.45 or _is_weak_answer(answer):
        print("[Orchestrator] Low confidence detected -> retrying with broader retrieval...\n")
        metrics["retries"] += 1

        try:
            retry_start = time.perf_counter()
            docs = retrieval_agent(query, source_type, source_value, k=5)
            metrics["retrieval_ms"] += (time.perf_counter() - retry_start) * 1000
            metrics["retrieved_chunks"] = len(docs)
            context = format_docs(docs)

            if not docs or not context.strip():
                return {
                    "answer": "I could not find relevant information in the source.",
                    "status": "Not Verified",
                    "confidence": 0.0,
                    "verification": "No supporting context was retrieved after retry.",
                    "summary": "No content available to summarize.",
                    "metrics": {
                        "retrieval_ms": round(metrics["retrieval_ms"], 2),
                        "summary_ms": round(metrics["summary_ms"], 2),
                        "generation_ms": round(metrics["generation_ms"], 2),
                        "verification_ms": round(metrics["verification_ms"], 2),
                        "total_ms": round((time.perf_counter() - start) * 1000, 2),
                        "retrieved_chunks": 0,
                        "retries": metrics["retries"],
                    },
                }

            generation_chain = build_generation_chain(source_type, source_value, k=5)

            summary_start = time.perf_counter()
            summary = summary_chain.invoke({"context": context})
            summary = _safe_summary(summary, context)
            metrics["summary_ms"] += (time.perf_counter() - summary_start) * 1000

            generation_start = time.perf_counter()
            answer = generation_chain.invoke({"question": query})
            answer = _safe_answer(answer)
            metrics["generation_ms"] += (time.perf_counter() - generation_start) * 1000

            verification_start = time.perf_counter()
            verification_text = verification_chain.invoke({
                "question": query,
                "answer": answer,
                "context": context,
            })
            result = _parse_verification_result(answer, verification_text)
            metrics["verification_ms"] += (time.perf_counter() - verification_start) * 1000
        except Exception as exc:
            return {"error": f"Retry pipeline failed: {type(exc).__name__}: {repr(exc)}"}

    if result["confidence"] < 0.30:
        answer = "I could not verify a reliable answer from the retrieved evidence. Please try a narrower question or provide a more relevant source."
        result = {
            "answer": answer,
            "status": "Not Verified",
            "confidence": result["confidence"],
            "verification": result.get("verification", "Verification unavailable."),
        }

    result["summary"] = summary
    result["metrics"] = {
        "retrieval_ms": round(metrics["retrieval_ms"], 2),
        "summary_ms": round(metrics["summary_ms"], 2),
        "generation_ms": round(metrics["generation_ms"], 2),
        "verification_ms": round(metrics["verification_ms"], 2),
        "total_ms": round((time.perf_counter() - start) * 1000, 2),
        "retrieved_chunks": metrics["retrieved_chunks"],
        "retries": metrics["retries"],
    }
    return result
