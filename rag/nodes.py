"""Node functions for the Self-RAG LangGraph workflow."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from rag.retriever import get_retriever
from rag.settings import get_settings
from rag.state import State


class RetrieveDecision(BaseModel):
    """Whether the knowledge base is needed."""

    should_retrieve: bool = Field(description="True when factual retrieval is needed.")


class RelevanceDecision(BaseModel):
    """Whether one document can help answer the question."""

    is_relevant: bool = Field(description="True when the document is useful for the question.")


class GroundednessDecision(BaseModel):
    """Whether an answer is fully supported by supplied context."""

    is_grounded: bool = Field(description="True when every answer claim is supported by context.")


class WebQuery(BaseModel):
    """A Tavily web-search query."""

    query: str = Field(description="A concise web-search query with 6 to 14 keywords.")


DECIDE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Decide whether factual retrieval is needed. "
            "Use should_retrieve=True for facts, data, domain knowledge, or when unsure. "
            "Use should_retrieve=False only for general conversation or stable general knowledge.",
        ),
        ("human", "Question: {question}"),
    ]
)

RELEVANCE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Set is_relevant=True only if this document contains information that helps answer "
            "the question. Prefer fewer, clearly useful documents.",
        ),
        ("human", "Question:\n{question}\n\nDocument:\n{document}"),
    ]
)

GROUNDEDNESS_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Set is_grounded=True only if every factual claim in the answer is supported by the "
            "provided context. Otherwise set is_grounded=False.",
        ),
        ("human", "Context:\n{context}\n\nAnswer:\n{answer}"),
    ]
)

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer only with information from the supplied context. "
            "If the context is insufficient, say so clearly.",
        ),
        ("human", "Question:\n{question}\n\nContext:\n{context}"),
    ]
)

DIRECT_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "Answer from general knowledge. Say clearly when you are unsure."),
        ("human", "{question}"),
    ]
)

REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Write one concise web-search query with 6 to 14 keywords. "
            "Use a different angle from previous queries. Return no explanation.",
        ),
        (
            "human",
            "Original question: {question}\n"
            "Search attempt: {attempt}\n"
            "Previous queries: {previous_queries}",
        ),
    ]
)


@lru_cache(maxsize=1)
def get_llm() -> Any:
    """Create the Gemini chat client only when a node needs it."""

    settings = get_settings()
    settings.require_google()
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(model=settings.gemini_chat_model, temperature=0)


@lru_cache(maxsize=1)
def get_retrieve_decider() -> Any:
    return get_llm().with_structured_output(RetrieveDecision, method="json_schema")


@lru_cache(maxsize=1)
def get_relevance_grader() -> Any:
    return get_llm().with_structured_output(RelevanceDecision, method="json_schema")


@lru_cache(maxsize=1)
def get_groundedness_grader() -> Any:
    return get_llm().with_structured_output(GroundednessDecision, method="json_schema")


@lru_cache(maxsize=1)
def get_query_rewriter() -> Any:
    return get_llm().with_structured_output(WebQuery, method="json_schema")


@lru_cache(maxsize=1)
def get_tavily_client() -> Any:
    settings = get_settings()
    settings.require_tavily()
    from tavily import TavilyClient  # type: ignore[import-untyped]

    return TavilyClient(api_key=settings.tavily_api_key)


def _message_text(message: Any) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            item.get("text", "")
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        )
    return str(content)


def decide_retrieval(state: State) -> dict[str, Any]:
    """Node 1: decide whether the question needs document retrieval."""

    result = get_retrieve_decider().invoke(
        DECIDE_PROMPT.format_messages(question=state["question"])
    )
    return {"need_retrieval": result.should_retrieve}


def generate_direct(state: State) -> dict[str, Any]:
    """Node 2a: answer from general knowledge without claiming verification."""

    result = get_llm().invoke(DIRECT_PROMPT.format_messages(question=state["question"]))
    return {
        "answer": _message_text(result),
        "answer_status": "direct_unverified",
        "is_grounded": None,
        "sources": [],
    }


def retrieve(state: State) -> dict[str, Any]:
    """Node 2b: retrieve top-k hybrid-search results from Qdrant."""

    return {"docs": get_retriever().invoke(state["question"])}


def is_relevant(state: State) -> dict[str, Any]:
    """Node 3: keep only documents that help answer the question."""

    relevant_docs: list[Document] = []
    for document in state.get("docs", []):
        decision = get_relevance_grader().invoke(
            RELEVANCE_PROMPT.format_messages(
                question=state["question"],
                document=document.page_content[:1500],
            )
        )
        if decision.is_relevant:
            relevant_docs.append(document)
    return {"relevant_docs": relevant_docs}


def extract_sources(state: State) -> dict[str, Any]:
    """Node 4: build de-duplicated document or web citations."""

    sources: list[dict[str, Any]] = []
    seen: set[str] = set()
    for document in state.get("relevant_docs", []):
        metadata = document.metadata
        if metadata.get("source") == "web":
            key = f"web::{metadata.get('url', '')}"
            if key not in seen:
                seen.add(key)
                sources.append(
                    {
                        "type": "web",
                        "title": metadata.get("title", "Web result"),
                        "url": metadata.get("url", ""),
                        "snippet": document.page_content[:300],
                    }
                )
            continue

        key = f"document::{metadata.get('source_path', metadata.get('source', ''))}"
        key += f"::{metadata.get('page', '')}"
        if key not in seen:
            seen.add(key)
            sources.append(
                {
                    "type": "document",
                    "title": metadata.get("source", "Document"),
                    "page": metadata.get("page", ""),
                    "snippet": document.page_content[:300],
                }
            )
    return {"sources": sources}


def generate_from_context(state: State) -> dict[str, Any]:
    """Node 5: answer using only documents that passed relevance grading."""

    context = "\n\n---\n\n".join(
        document.page_content for document in state.get("relevant_docs", [])
    ).strip()
    if not context:
        return {"answer": "No relevant information found.", "context": ""}
    result = get_llm().invoke(
        RAG_PROMPT.format_messages(question=state["question"], context=context)
    )
    return {"answer": _message_text(result), "context": context}


def grade_hallucination(state: State) -> dict[str, Any]:
    """Node 6: verify that the answer is fully supported by context."""

    context = state.get("context", "")
    answer = state.get("answer", "")
    if not context or not answer:
        return {"is_grounded": False, "answer_status": "unverified"}
    decision = get_groundedness_grader().invoke(
        GROUNDEDNESS_PROMPT.format_messages(context=context, answer=answer)
    )
    if decision.is_grounded:
        return {"is_grounded": True, "answer_status": "verified"}
    return {
        "is_grounded": False,
        "answer_status": "unverified",
        "answer": f"{answer}\n\nNote: This answer could not be fully verified.",
    }


def rewrite_query(state: State) -> dict[str, Any]:
    """Node 7: produce a new Tavily query for the next fallback attempt."""

    attempted = state.get("attempted_web_queries", [])
    result = get_query_rewriter().invoke(
        REWRITE_PROMPT.format_messages(
            question=state["question"],
            attempt=len(attempted) + 1,
            previous_queries=", ".join(attempted) or "none",
        )
    )
    query = result.query.strip()
    if not query:
        query = state["question"]
    if query in attempted:
        query = f"{query} additional sources attempt {len(attempted) + 1}"
    return {"web_query": query}


def web_search(state: State) -> dict[str, Any]:
    """Node 8: search Tavily and wrap results as LangChain documents."""

    query = state.get("web_query") or state["question"]
    response = get_tavily_client().search(query=query, max_results=5, search_depth="advanced")
    documents = [
        Document(
            page_content=(
                f"TITLE: {result.get('title', '')}\n"
                f"URL: {result.get('url', '')}\n"
                f"CONTENT:\n{result.get('content', '')}"
            ),
            metadata={
                "source": "web",
                "title": result.get("title", ""),
                "url": result.get("url", ""),
            },
        )
        for result in response.get("results", [])
    ]
    return {
        "docs": documents,
        "web_search_attempts": state.get("web_search_attempts", 0) + 1,
        "attempted_web_queries": [*state.get("attempted_web_queries", []), query],
    }


def no_docs_fallback(state: State) -> dict[str, Any]:
    """Node 9: return a clear response after all retrieval paths are exhausted."""

    return {
        "answer": (
            "I could not find relevant information in the knowledge base or through web search. "
            "Try rephrasing the question or ingesting a relevant PDF."
        ),
        "context": "",
        "sources": [],
        "is_grounded": None,
        "answer_status": "not_found",
    }
