import re

_STOP_WORDS = {
    "the", "and", "for", "with", "that", "this", "from", "have", "are", "was", "were",
    "into", "about", "your", "their", "they", "them", "then", "than", "also", "such",
    "when", "what", "where", "which", "will", "would", "could", "should", "there", "here",
    "how", "why", "who", "whom", "whose", "can", "may", "might", "does", "did", "has", "had",
    "been", "being", "get", "got", "use", "used", "using",
}


def _normalize_text(text):
    return re.sub(r"\s+", " ", text or "").strip()


def _tokenize(text):
    return [
        word
        for word in re.findall(r"\b[a-zA-Z0-9]{3,}\b", (text or "").lower())
        if word not in _STOP_WORDS
    ]


def _extract_entity_candidate(query):
    query = query.strip().lower().rstrip(" ?.")
    match = re.match(r"(what is|define|what are)\s+(.+)$", query)
    return match.group(2).strip() if match else ""


def _is_component_query(query_l):
    return any(
        token in query_l
        for token in ["component", "components", "componrnt", "componant", "componenet", "parts of rag", "elements of rag"]
    )


def _is_objective_query(query_l):
    return any(token in query_l for token in ["objective", "goal", "aim", "purpose"])


def _is_working_query(query_l):
    return any(
        token in query_l
        for token in ["working of", "how rag works", "working rag", "workflow of rag", "how does rag work"]
    )


def _looks_like_heading_noise(sentence):
    sentence_l = sentence.lower().strip()
    if re.match(r"^\d+(\.\d+)*\s+", sentence_l):
        return True
    if sentence_l.startswith(("chapter ", "objectives ", "table of contents", "contents ")):
        return True
    return False


def _looks_like_toc_noise(text):
    text_l = (text or "").lower()
    if "table of contents" in text_l or text_l.startswith("contents "):
        return True
    return len(re.findall(r"\b\d+(\.\d+)*\b", text_l)) >= 8 and "introduction" in text_l


def _is_low_quality_sentence(sentence):
    sentence = _normalize_text(sentence)
    if len(sentence) < 35:
        return True
    if sentence.count(":") > 2:
        return True
    if sentence.lower().startswith(("fig", "figure", "table")):
        return True
    return False


def _definition_patterns(entity_candidate):
    entity = re.escape(entity_candidate) if entity_candidate else ""
    patterns = [
        r"\bretrieval[-\s]+augmented[-\s]+generation\s*\(\s*rag\s*\)\s+is\s+[^.!?\n]+",
        r"\brag\s*\([^)]*\)\s+is\s+[^.!?\n]+",
        r"\brag\s+is\s+[^.!?\n]+",
    ]
    if entity:
        patterns.extend([
            rf"\b{entity}\s+is\s+[^.!?\n]+",
            rf"\b{entity}\s+refers\s+to\s+[^.!?\n]+",
            rf"\b{entity}\s+stands\s+for\s+[^.!?\n]+",
        ])
    return patterns


def _extract_definition_candidate(query_clean, docs):
    entity_candidate = _extract_entity_candidate(query_clean)
    if not entity_candidate:
        return None

    for chunk_idx, doc in enumerate(docs, start=1):
        text = _normalize_text(getattr(doc, "page_content", ""))
        if not text or _looks_like_toc_noise(text):
            continue

        for pattern in _definition_patterns(entity_candidate):
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if not match:
                continue

            snippet = _normalize_text(match.group(0))
            snippet_l = snippet.lower()

            if _looks_like_heading_noise(snippet):
                continue
            if "illustrated in figure" in snippet_l or "shown in figure" in snippet_l:
                continue

            if entity_candidate in {"rag", "retrieval augmented generation"}:
                has_core_terms = (
                    "retrieval" in snippet_l and "generation" in snippet_l
                ) or any(
                    word in snippet_l
                    for word in ["framework", "method", "approach", "technique", "system", "paradigm"]
                )
                if not has_core_terms:
                    continue

            return snippet, chunk_idx
    return None


def _extract_pattern_candidate(docs, patterns, min_length=30):
    for chunk_idx, doc in enumerate(docs, start=1):
        text = _normalize_text(getattr(doc, "page_content", ""))
        if not text or _looks_like_toc_noise(text):
            continue

        for pattern in patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                snippet = _normalize_text(match.group(0))
                if len(snippet) >= min_length and not _looks_like_heading_noise(snippet):
                    return snippet, chunk_idx
    return None


def _is_component_list_meaningful(snippet):
    snippet_l = snippet.lower()
    if re.fullmatch(r".*:\s*\d+\.?", snippet_l):
        return False

    numbered_items = re.findall(r"\d+\.\d+\.\d+\s+([A-Za-z][A-Za-z\s-]{3,40})", snippet)
    cleaned = []
    for item in numbered_items:
        item_clean = _normalize_text(item).strip(" -.")
        if item_clean and item_clean.lower() not in {"references", "contents"}:
            cleaned.append(item_clean)

    if cleaned:
        unique_items = []
        for item in cleaned:
            if item not in unique_items:
                unique_items.append(item)
        return f"The key components are: {', '.join(unique_items[:6])}."

    after_colon = snippet.split(":", 1)[1].strip() if ":" in snippet else snippet
    if len(re.findall(r"[A-Za-z]{4,}", after_colon)) < 3:
        return False
    if re.search(r"\b(embedding model|retriever|generator|augmentation)\b", after_colon.lower()):
        return f"The key components are: {after_colon.rstrip('.')}."
    return False


def _split_sentences(text):
    return [
        _normalize_text(sentence)
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", text or "")
        if _normalize_text(sentence)
    ]


def _score_sentence(sentence, query_terms, is_definition_query, entity_candidate, acronym_terms):
    sentence_l = sentence.lower()
    sent_tokens = set(_tokenize(sentence))
    if not sent_tokens:
        return 0.0

    overlap = len(query_terms & sent_tokens)
    density = overlap / max(len(sent_tokens), 1)
    score = overlap * 2 + density

    if " is " in f" {sentence_l} " or " refers to " in sentence_l:
        score += 0.5

    if is_definition_query:
        if any(re.search(rf"\b{re.escape(term.lower())}\b\s+is\b", sentence_l) for term in acronym_terms):
            score += 8
        if entity_candidate and re.search(rf"\b{re.escape(entity_candidate)}\b\s+is\b", sentence_l):
            score += 8
        if entity_candidate in {"rag", "retrieval augmented generation"} and "retrieval augmented generation" in sentence_l:
            score += 6
        if sentence_l.startswith("the ") and " is " in sentence_l:
            score += 2

    return score


def generation_agent(query, docs, max_sentences=3):
    query_clean = query.strip()
    query_l = query_clean.lower()
    query_terms = set(_tokenize(query_clean))
    is_definition_query = query_l.startswith(("what is", "define", "what are"))
    entity_candidate = _extract_entity_candidate(query_clean)

    acronym_terms = re.findall(r"\b[A-Z]{2,}\b", query_clean)
    if entity_candidate:
        acronym_terms.append(entity_candidate.upper())

    if not docs:
        return (
            "Final Answer:\n"
            "I could not find relevant information in the retrieved context.\n"
            "Please provide a better source or ask a narrower question."
        )

    if _is_objective_query(query_l):
        candidate = _extract_pattern_candidate(
            docs,
            [
                r"\bmain objective[^.!?\n]*\.",
                r"\bobjective[^.!?\n]*is to[^.!?\n]*\.",
                r"\bgoal[^.!?\n]*is to[^.!?\n]*\.",
                r"\baim[^.!?\n]*is to[^.!?\n]*\.",
            ],
        )
        if candidate:
            sentence, chunk_idx = candidate
            return f"Final Answer:\n{sentence}\n\nSources: [{chunk_idx}]"

    if _is_component_query(query_l):
        for chunk_idx, doc in enumerate(docs, start=1):
            text = _normalize_text(getattr(doc, "page_content", ""))
            if not text or _looks_like_toc_noise(text):
                continue

            patterns = [
                r"key components[^:]*:\s*([^.\n]+)",
                r"consists of the following key components[^:]*:\s*([^.\n]+)",
                r"main components[^:]*:\s*([^.\n]+)",
            ]
            for pattern in patterns:
                match = re.search(pattern, text, flags=re.IGNORECASE)
                if match:
                    candidate = _is_component_list_meaningful(match.group(1).strip())
                    if candidate:
                        return f"Final Answer:\n{candidate}\n\nSources: [{chunk_idx}]"

            fallback_match = re.search(
                r"(a typical rag system consists of the following key components[^.!?\n]*)",
                text,
                flags=re.IGNORECASE,
            )
            if fallback_match:
                candidate = _is_component_list_meaningful(fallback_match.group(1).strip())
                if candidate:
                    return f"Final Answer:\n{candidate}\n\nSources: [{chunk_idx}]"

    if _is_working_query(query_l):
        candidate = _extract_pattern_candidate(
            docs,
            [
                r"\bretrieval[-\s]+augmented[-\s]+generation\s*\(rag\)\s*[^.!?\n]*\.",
                r"\brag\s+works[^.!?\n]*\.",
                r"\brag\s+.*?(combines|integrates)[^.!?\n]*\.",
            ],
            min_length=40,
        )
        if candidate:
            sentence, chunk_idx = candidate
            return f"Final Answer:\n{sentence}\n\nSources: [{chunk_idx}]"

    if is_definition_query:
        direct = _extract_definition_candidate(query_clean, docs)
        if direct:
            sentence, chunk_idx = direct
            return f"Final Answer:\n{sentence}\n\nSources: [{chunk_idx}]"

    candidates = []
    for chunk_idx, doc in enumerate(docs, start=1):
        text = getattr(doc, "page_content", "")
        if not text or _looks_like_toc_noise(text):
            continue

        for sentence in _split_sentences(text):
            sentence_l = sentence.lower()
            if _looks_like_heading_noise(sentence) or _is_low_quality_sentence(sentence):
                continue
            if "overview of" in sentence_l or "figure " in sentence_l:
                continue

            score = _score_sentence(sentence, query_terms, is_definition_query, entity_candidate, acronym_terms)
            if score > 0:
                candidates.append((score, chunk_idx, sentence))

    if not candidates:
        return (
            "Final Answer:\n"
            "I could not extract reliable evidence from the retrieved chunks."
        )

    candidates.sort(key=lambda item: item[0], reverse=True)
    top = [item for item in candidates if item[0] >= 1.5][:max_sentences]

    if not top:
        return (
            "Final Answer:\n"
            "I could not find direct evidence for this question in the source. "
            "Try a more specific query or a richer source document."
        )

    lines = []
    used_chunks = []
    for _, chunk_idx, sentence in top:
        cleaned = _normalize_text(sentence).strip('"')
        if cleaned and cleaned not in lines:
            lines.append(cleaned)
            used_chunks.append(chunk_idx)

    answer_text = " ".join(lines)
    citations = ", ".join(f"[{idx}]" for idx in sorted(set(used_chunks)))
    return f"Final Answer:\n{answer_text}\n\nSources: {citations}"
