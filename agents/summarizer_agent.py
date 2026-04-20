import re
from collections import Counter

_STOP_WORDS = {
    "the", "and", "for", "with", "that", "this", "from", "have", "are", "was", "were",
    "into", "about", "your", "their", "they", "them", "then", "than", "also", "such",
    "when", "what", "where", "which", "will", "would", "could", "should", "there", "here",
    "how", "why", "who", "whom", "whose", "can", "may", "might", "does", "did", "has", "had"
}


def _normalize_text(text):
    return re.sub(r"\s+", " ", text or "").strip()


def _split_sentences(text):
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [_normalize_text(part) for part in parts if _normalize_text(part)]


def _is_good_sentence(sentence):
    sentence_l = sentence.lower()
    if len(sentence) < 30:
        return False
    if sentence_l.startswith(("figure", "table", "chapter", "contents")):
        return False
    if re.match(r"^\d+(\.\d+)*\s+", sentence_l):
        return False
    return True


def summarizer_agent(query, docs, max_sentences=3):
    context_parts = [
        getattr(doc, "page_content", "")
        for doc in docs
        if getattr(doc, "page_content", None)
    ]
    context = " ".join(context_parts)

    if not _normalize_text(context):
        return "Summary:\nNo content available to summarize."

    sentences = _split_sentences(context)
    if not sentences:
        return "Summary:\nNo content available to summarize."

    words = re.findall(r"\b[a-zA-Z]{3,}\b", context.lower())
    filtered_words = [word for word in words if word not in _STOP_WORDS]
    freq = Counter(filtered_words)

    query_terms = {
        word for word in re.findall(r"\b[a-zA-Z]{3,}\b", query.lower())
        if word not in _STOP_WORDS
    }

    scored = []
    seen_sentences = set()

    for idx, sentence in enumerate(sentences):
        normalized_sentence = _normalize_text(sentence)
        if not _is_good_sentence(normalized_sentence):
            continue

        sentence_key = normalized_sentence.lower()
        if sentence_key in seen_sentences:
            continue
        seen_sentences.add(sentence_key)

        sentence_words = re.findall(r"\b[a-zA-Z]{3,}\b", normalized_sentence.lower())
        score = sum(freq.get(word, 0) for word in sentence_words)
        score += sum(2 for word in sentence_words if word in query_terms)

        scored.append((score, idx, normalized_sentence))

    if not scored:
        summary = " ".join(sentences[:max_sentences])
    else:
        top = sorted(scored, key=lambda item: item[0], reverse=True)[:max_sentences]
        top = sorted(top, key=lambda item: item[1])
        summary = " ".join(item[2] for item in top)

    summary = _normalize_text(summary)

    evidence_lines = []
    for idx, doc in enumerate(docs[:3], start=1):
        snippet = _normalize_text(getattr(doc, "page_content", ""))
        if snippet:
            evidence_lines.append(f"[{idx}] {snippet[:140]}...")

    evidence_text = "\n".join(evidence_lines) if evidence_lines else "No evidence snippets available."

    return f"Summary:\n{summary}\n\nEvidence:\n{evidence_text}"
