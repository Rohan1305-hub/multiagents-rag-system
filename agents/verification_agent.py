import re

_STOP_WORDS = {
    "the", "and", "for", "with", "that", "this", "from", "have", "are", "was", "were",
    "into", "about", "your", "their", "they", "them", "then", "than", "also", "such",
    "when", "what", "where", "which", "will", "would", "could", "should", "there", "here",
    "how", "why", "who", "whom", "whose", "can", "may", "might", "does", "did", "has", "had",
}


def _normalize_text(text):
    return re.sub(r"\s+", " ", text or "").strip()


def _token_set(text):
    return {
        token
        for token in re.findall(r"\b[a-zA-Z0-9]{3,}\b", (text or "").lower())
        if token not in _STOP_WORDS
    }


def _jaccard_similarity(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _overlap_ratio(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / max(len(a), 1)


def _looks_malformed(sentence):
    sentence = _normalize_text(sentence)
    if len(sentence) < 15:
        return True
    if re.fullmatch(r".*:\s*\d+\.?", sentence):
        return True
    if len(re.findall(r"[A-Za-z]{3,}", sentence)) < 3:
        return True
    return False


def verification_agent(query, answer, docs):
    answer_body = _normalize_text(answer.replace("Final Answer:", " "))
    answer_body = re.sub(
        r"Sources:\s*\[[^\]]+\](?:\s*,\s*\[[^\]]+\])*",
        " ",
        answer_body,
        flags=re.IGNORECASE,
    )
    answer_body = _normalize_text(answer_body)

    answer_sentences = [
        _normalize_text(sentence)
        for sentence in re.split(r"[.!?]\s*", answer_body)
        if _normalize_text(sentence)
    ]

    chunk_texts = [
        _normalize_text(getattr(doc, "page_content", ""))
        for doc in docs
        if _normalize_text(getattr(doc, "page_content", ""))
    ]

    if not answer_sentences or not chunk_texts:
        return {
            "answer": answer,
            "status": "Not Verified",
            "confidence": 0.0,
            "supported_sentences": 0,
            "total_sentences": len(answer_sentences),
        }

    query_tokens = _token_set(query)
    sentence_scores = []
    supported_sentences = 0

    for sentence in answer_sentences:
        sentence_tokens = _token_set(sentence)
        if not sentence_tokens or _looks_malformed(sentence):
            sentence_scores.append(0.0)
            continue

        best_score = 0.0
        for chunk in chunk_texts:
            chunk_tokens = _token_set(chunk)

            jaccard_score = _jaccard_similarity(sentence_tokens, chunk_tokens)
            coverage_score = _overlap_ratio(sentence_tokens, chunk_tokens)
            candidate_score = (0.4 * jaccard_score) + (0.6 * coverage_score)

            if sentence.lower() in chunk.lower():
                candidate_score = max(candidate_score, 1.0)

            if query_tokens:
                query_alignment = _overlap_ratio(query_tokens, chunk_tokens)
                candidate_score += 0.1 * query_alignment

            best_score = max(best_score, min(candidate_score, 1.0))

        if best_score >= 0.5:
            supported_sentences += 1

        sentence_scores.append(best_score)

    score = sum(sentence_scores) / len(sentence_scores)

    if score >= 0.7:
        status = "Highly Verified"
    elif score >= 0.4:
        status = "Partially Verified"
    else:
        status = "Not Verified"

    return {
        "answer": answer,
        "status": status,
        "confidence": round(score, 2),
        "supported_sentences": supported_sentences,
        "total_sentences": len(answer_sentences),
    }
