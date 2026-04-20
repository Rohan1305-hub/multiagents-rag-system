from langchain_core.prompts import PromptTemplate


def get_generation_prompt():
    return PromptTemplate.from_template(
        """
You are a helpful RAG assistant.

Answer the question only using the provided context.
If the answer is not supported by the context, say exactly:
I could not verify the answer from the retrieved context.

Question:
{question}

Context:
{context}

Instructions:
- Use only the provided context.
- Do not add outside knowledge.
- Give a clear, factual, concise answer.
- Use plain text only.
- Do not use markdown headings, bullet points, or bold text.
- If the question asks for multiple items, separate them in one sentence using commas.
- If the context is insufficient, return exactly:
I could not verify the answer from the retrieved context.

Answer:
""".strip()
    )


def get_verification_prompt():
    return PromptTemplate.from_template(
        """
You are a verification agent in a RAG system.

Your task is to check whether the answer is supported by the provided context.

Question:
{question}

Answer:
{answer}

Context:
{context}

Instructions:
- Use only the provided context.
- Do not use outside knowledge.
- Your first line must be exactly one of:
Fully supported
Partially supported
Not supported
- On the next line, write:
Confidence: <number between 0 and 1>
- Then write one short explanation in plain text.
- Do not use markdown, bullets, or extra headings.

Verification:
""".strip()
    )


def get_summary_prompt():
    return PromptTemplate.from_template(
        """
You are a summarization agent in a RAG system.

Summarize the following context into a short, clear, evidence-based summary.

Context:
{context}

Instructions:
- Use only the provided context.
- Keep the summary concise.
- Include only the most important points.
- Do not add information not present in the context.
- Use plain text only.
- Do not use markdown headings, bullet points, or bold text.
- Write the summary as 2 to 4 sentences.

Summary:
""".strip()
    )
