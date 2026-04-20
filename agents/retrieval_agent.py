import re

from vectorstore.db import create_vector_db

_RETRIEVER_CACHE = {}

_STOP_WORDS = {
    "the", "and", "for", "with", "that", "this", "from", "have", "are", "was", "were",
    "into", "about", "your", "their", "they", "them", "then", "than", "also", "such",
    "when", "what", "where", "which", "will", "would", "could", "should", "there", "here",
    "how", "why", "who", "whom", "whose", "can", "may", "might", "does", "did", "has", "had",
}

_ACRONYM_EXPANSIONS = {
    "rag": "retrieval augmented generation",
    "llm": "large language model",
}


def _normalize_text(text):
    return re.sub(r"\s+", " ", text or "").strip()


def _expand_query(query):
    query = _normalize_text(query)
    tokens = set(re.findall(r"\b[a-zA-Z0-9]+\b", query.lower()))
    additions = [expansion for acronym, expansion in _ACRONYM_EXPANSIONS.items() if acronym in tokens]
    return f"{query} {' '.join(additions)}".strip() if additions else query


def _tokenize(text):
    return {
        token
        for token in re.findall(r"\b[a-zA-Z0-9]{3,}\b", (text or "").lower())
        if token not in _STOP_WORDS
    }


def _is_definition_query(query_l):
    return query_l.startswith("what is") or query_l.startswith("define")


def _is_component_query(query_l):
    return any(
        phrase in query_l
        for phrase in ["component", "components", "parts of rag", "elements of rag", "modules of rag"]
    )


def _is_objective_query(query_l):
    return any(word in query_l for word in ["objective", "goal", "aim", "purpose"])


def _is_working_query(query_l):
    return any(
        phrase in query_l
        for phrase in ["working of", "how rag works", "workflow of rag", "how does rag work"]
    )


def _looks_like_toc_noise(text):
    text_l = (text or "").lower()
    if "table of contents" in text_l or text_l.startswith("contents "):
        return True

    numbered_hits = len(re.findall(r"\b\d+(\.\d+)*\b", text_l))
    return numbered_hits >= 8 and "introduction" in text_l


def _extract_entity(query_l):
    return query_l.replace("what is", "").replace("define", "").strip(" ?.")


def _score_doc(query, doc):
    query_l = query.lower().strip()
    query_tokens = _tokenize(query)
    content = getattr(doc, "page_content", "") or ""
    content_l = content.lower()
    doc_tokens = _tokenize(content)

    overlap = len(query_tokens & doc_tokens)
    density = overlap / max(len(query_tokens), 1)
    score = overlap * 2 + density

    if _looks_like_toc_noise(content):
        score -= 8

    if _is_definition_query(query_l):
        entity = _extract_entity(query_l)
        if entity and re.search(rf"\b{re.escape(entity)}\b\s+is\b", content_l):
            score += 6
        if " is " in f" {content_l} ":
            score += 1

    if _is_component_query(query_l):
        if "component" in content_l or "components" in content_l:
            score += 3
        if any(term in content_l for term in ["embedding model", "retriever", "generator", "augmentation"]):
            score += 4

    if _is_objective_query(query_l) and "objective" in content_l:
        score += 2

    if _is_working_query(query_l) and any(term in content_l for term in ["works", "workflow", "process", "retrieval"]):
        score += 2

    return score


def _rerank_docs(query, docs, k):
    reranked = [(_score_doc(query, doc), doc) for doc in docs]
    reranked.sort(key=lambda item: item[0], reverse=True)
    return [doc for score, doc in reranked[:k] if score > 0]


def format_docs(docs):
    return "\n\n".join(
        doc.page_content.strip()
        for doc in docs
        if getattr(doc, "page_content", "").strip()
    )


def retrieval_agent(query, source_type, source_value, k=3):
    db = create_vector_db(source_type, source_value)

    query_clean = _normalize_text(query)
    query_l = query_clean.lower()
    retrieval_query = _expand_query(query_clean)

    is_definition = _is_definition_query(query_l)
    search_mode = "similarity" if is_definition else "mmr"
    retriever_cache_key = f"{source_type}:{source_value}:{search_mode}:{k}"

    if retriever_cache_key in _RETRIEVER_CACHE:
        retriever = _RETRIEVER_CACHE[retriever_cache_key]
    else:
        if is_definition:
            retriever = db.as_retriever(
                search_type="similarity",
                search_kwargs={"k": max(5, k)},
            )
        else:
            retriever = db.as_retriever(
                search_type="mmr",
                search_kwargs={
                    "k": k,
                    "fetch_k": max(10, k * 3),
                    "lambda_mult": 0.7,
                },
            )
        _RETRIEVER_CACHE[retriever_cache_key] = retriever

    docs = retriever.invoke(retrieval_query)
    if not docs:
        return []

    return _rerank_docs(query_clean, docs, k)


def get_context(query, source_type, source_value, k=3):
    docs = retrieval_agent(query, source_type, source_value, k=k)
    return format_docs(docs)
