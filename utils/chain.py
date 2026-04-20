from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

from agents.retrieval_agent import get_context
from utils.llm import get_llm
from utils.prompts import (
    get_generation_prompt,
    get_summary_prompt,
    get_verification_prompt,
)


def build_generation_chain(source_type, source_value, k=3):
    return (
        {
            "question": RunnableLambda(lambda x: x["question"]),
            "context": RunnableLambda(
                lambda x: get_context(
                    x["question"],
                    source_type,
                    source_value,
                    k=k,
                )
            ),
        }
        | get_generation_prompt()
        | get_llm()
        | StrOutputParser()
    )


def build_summary_chain():
    return get_summary_prompt() | get_llm() | StrOutputParser()


def build_verification_chain():
    return get_verification_prompt() | get_llm() | StrOutputParser()
