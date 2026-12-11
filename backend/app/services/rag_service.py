import asyncio
import re
from typing import AsyncIterator, List, Tuple
from huggingface_hub import InferenceClient
from langchain_core.documents import Document

from app.core.config import Settings, get_settings
from app.core.logging_config import get_logger
from app.models.schemas import AskResponse, ChatMessage, SourceChunk
from app.services.chat_memory import format_history
from app.services.vector_store import VectorStoreService

logger = get_logger(__name__)

TOP_K = 8
MIN_RELEVANCE_SCORE = 0.08
HF_MODEL_ID = "meta-llama/Meta-Llama-3.1-8B-Instruct"
HF_FALLBACK_MODEL_ID = "HuggingFaceH4/zephyr-7b-beta"

SYSTEM_PROMPT = """
You are an intelligent, conversational, and highly capable research assistant.
Your goal is to provide clear, concise, and helpful answers based ONLY on the provided context.

Instructions:
1. Synthesize the provided context to answer the user's question directly and naturally.
2. DO NOT use robotic phrases like "Based on the provided context, it appears that..." or "The document mentions...". Just answer the question directly as if you already know the information.
3. If the context does not contain the answer, simply state politely that the provided documents don't contain enough information to answer that specific question. Do not guess.
4. Use markdown formatting (bullet points, bold text) to make your answers easy to read.
"""

USER_PROMPT_TEMPLATE = """{history}

Context from documents:
{context}

Question:
{question}

Answer using only the context above.
"""

STOP_WORDS = {
    "about", "after", "again", "also", "and", "are", "because", "before",
    "being", "between", "could", "does", "from", "have", "into", "just",
    "more", "most", "only", "other", "should", "some", "than", "that",
    "their", "there", "these", "they", "this", "those", "through", "under",
    "very", "what", "when", "where", "which", "while", "with", "would",
    "your", "you", "the", "for", "was", "were", "will", "who", "why",
    "how", "can", "does", "did", "has", "had", "his", "her", "its", "our",
    "not", "but", "all", "any", "out", "too", "use", "using",
}

SUMMARY_TERMS = {
    "summary",
    "summarize",
    "overview",
    "gist",
    "main",
    "points",
    "key",
}


def _significant_terms(text: str) -> set[str]:
    return {
        term
        for term in re.findall(r"\w+", text.lower())
        if len(term) > 2 and term not in STOP_WORDS
    }


def _is_summary_request(question: str) -> bool:
    terms = _significant_terms(question)
    return bool(terms.intersection(SUMMARY_TERMS))


def _build_context(
    docs_with_scores: List[Tuple[Document, float]]
) -> Tuple[str, List[SourceChunk]]:

    parts: List[str] = []
    sources: List[SourceChunk] = []

    for idx, (doc, score) in enumerate(docs_with_scores, start=1):

        meta = doc.metadata or {}

        filename = str(meta.get("source", "unknown"))
        page = meta.get("page")

        confidence = max(0.0, min(1.0, float(score)))

        header = f"[{idx}] {filename}"

        if page is not None:
            header += f" (page {page})"

        parts.append(f"{header}\n{doc.page_content}")

        sources.append(
            SourceChunk(
                content=doc.page_content[:500],
                filename=filename,
                page=int(page) if page is not None else None,
                score=round(confidence, 4),
                metadata=dict(meta),
            )
        )

    return "\n\n---\n\n".join(parts), sources


class RAGService:

    def __init__(
        self,
        settings: Settings | None = None,
        vector_store: VectorStoreService | None = None,
    ):

        self.settings = settings or get_settings()

        self.vector_store = (
            vector_store or VectorStoreService(self.settings)
        )

        self._llm = None

    def _get_llm(self):

        if self._llm is None:

            self._llm = InferenceClient(
                token=self.settings.hf_token,
                provider="auto",
                timeout=min(self.settings.llm_timeout_seconds, 45.0),
            )

        return self._llm

    def retrieve(
        self,
        question: str,
        k: int = TOP_K,
        history: List[ChatMessage] | None = None,
    ) -> Tuple[str, List[SourceChunk]]:
        retrieval_query = question
        query_terms = _significant_terms(question)
        if history:
            recent_history = history[-4:]
            # Resolve short or pronoun-based follow-ups against the recent
            # conversation while preserving the user's exact question in the
            # vector query.
            followup_markers = {"it", "this", "that", "they", "them", "its", "he", "she"}
            unresolved_terms = query_terms.intersection(followup_markers)
            if not query_terms or unresolved_terms:
                retrieval_query = " ".join(
                    [message.content for message in recent_history] + [question]
                )
                query_terms = _significant_terms(retrieval_query)

        results = self.vector_store.similarity_search_with_score(
            retrieval_query,
            k=k,
        )
        if _is_summary_request(question):
            results = results
        else:
            results = [
                (document, score)
                for document, score in results
                if score >= MIN_RELEVANCE_SCORE
                and query_terms
                and query_terms.intersection(_significant_terms(document.page_content))
            ]

        if not results:
            return "", []

        return _build_context(results)

    async def ask(
        self,
        question: str,
        history: List[ChatMessage] | None = None,
    ) -> AskResponse:

        history = history or []

        context, sources = self.retrieve(question, history=history)

        if not context.strip():
            answer = (
                "I couldn't find relevant information for that question in the "
                "uploaded documents. Try asking about a term or detail that "
                "appears in them."
                if self.vector_store.has_documents()
                else "No documents are indexed yet. Upload a readable PDF first."
            )
            return AskResponse(
                answer=answer,
                sources=[],
            )

        history_text = format_history(history)

        user_content = USER_PROMPT_TEMPLATE.format(
            history=history_text,
            context=context,
            question=question,
        )

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        last_error: Exception | None = None

        if not self.settings.hf_token.strip():
            logger.warning("HF_TOKEN is not configured; returning retrieved context")
            return AskResponse(
                answer=(
                    "Answer generation is not configured, but these relevant "
                    f"document passages may help:\n\n{context}"
                ),
                sources=sources,
            )

        llm = self._get_llm()
        model_ids = (
            self.settings.hf_model_id.strip() or HF_MODEL_ID,
            self.settings.hf_fallback_model_id.strip() or HF_FALLBACK_MODEL_ID,
        )
        seen_model_ids = set()
        for model_id in model_ids:
            if model_id in seen_model_ids:
                continue
            seen_model_ids.add(model_id)
            try:
                response = await asyncio.to_thread(
                    llm.chat_completion,
                    model=model_id,
                    messages=messages,
                    max_tokens=512,
                    temperature=0.2,
                )
                answer = response.choices[0].message.content
                if isinstance(answer, str) and answer.strip():
                    return AskResponse(answer=answer.strip(), sources=sources)
                raise ValueError("The language model returned an empty answer")
            except Exception as exc:
                last_error = exc
                logger.warning("Hugging Face model %s failed: %s", model_id, exc)

        logger.error("All Hugging Face models failed: %s", last_error)
        return AskResponse(
            answer=(
                "I could not reach a hosted language model, so here are the "
                "relevant passages retrieved from your documents:\n\n"
                f"{context}"
            ),
            sources=sources,
        )

    async def ask_stream(
        self,
        question: str,
        history: List[ChatMessage] | None = None,
    ) -> AsyncIterator[str]:

        response = await self.ask(question, history)

        yield response.answer