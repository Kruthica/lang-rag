from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

BASE_DIR = Path(__file__).resolve().parent
LLM_DIR = BASE_DIR / "downloaded_rag_model"
EMBED_DIR = BASE_DIR / "downloaded_embed_model"

CHUNK_SIZE = 700
CHUNK_OVERLAP = 100
TOP_K = 3
MAX_CONTEXT_CHARS = 2400


@dataclass
class DocChunk:
    text: str
    page: int | None


class DocumentIndex:
    """In-memory retriever over a single document's chunks."""

    def __init__(self, chunks: list[DocChunk], embedder: Any = None):
        self.chunks = chunks
        self.embedder = embedder
        texts = [c.text for c in chunks]

        if embedder is not None:
            self._embeddings = embedder.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            self._vectorizer = None
            self._tfidf_matrix = None
        else:
            self._embeddings = None
            self._vectorizer = TfidfVectorizer(stop_words="english")
            self._tfidf_matrix = self._vectorizer.fit_transform(texts)

    def retrieve(self, query: str, top_k: int = TOP_K) -> list[DocChunk]:
        if not self.chunks:
            return []

        if _is_summary_request(query):
            return _sample_across_document(self.chunks, max_chars=MAX_CONTEXT_CHARS)

        if self._embeddings is not None and self.embedder is not None:
            q_vec = self.embedder.encode(
                [query],
                normalize_embeddings=True,
                show_progress_bar=False,
            )[0]
            scores = np.dot(self._embeddings, q_vec)
        else:
            q_vec = self._vectorizer.transform([query])
            scores = cosine_similarity(self._tfidf_matrix, q_vec).ravel()

        top_indices = np.argsort(scores)[::-1][:top_k]
        selected: list[DocChunk] = []
        total_chars = 0
        for idx in sorted(top_indices):
            chunk = self.chunks[int(idx)]
            if total_chars + len(chunk.text) > MAX_CONTEXT_CHARS and selected:
                break
            selected.append(chunk)
            total_chars += len(chunk.text)
        return selected


def _is_summary_request(question: str) -> bool:
    q = question.lower()
    keywords = ("summarize", "summary", "overview", "gist", "main points", "key points")
    return any(word in q for word in keywords)


def _sample_across_document(chunks: list[DocChunk], max_chars: int) -> list[DocChunk]:
    """Select evenly spaced chunks across the whole document for summaries."""
    if not chunks:
        return []
    selected: list[DocChunk] = []
    total_chars = 0
    step = max(1, len(chunks) // 4)
    for i in range(0, len(chunks), step):
        chunk = chunks[i]
        if total_chars + len(chunk.text) > max_chars and selected:
            break
        selected.append(chunk)
        total_chars += len(chunk.text)
    return selected


def _chunk_text(text: str, page: int | None) -> list[DocChunk]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    chunks: list[DocChunk] = []
    start = 0
    step = max(1, CHUNK_SIZE - CHUNK_OVERLAP)
    while start < len(cleaned):
        piece = cleaned[start : start + CHUNK_SIZE].strip()
        if piece:
            chunks.append(DocChunk(text=piece, page=page))
        start += step
    return chunks


def load_document_chunks(document_path: str) -> list[DocChunk]:
    path = Path(document_path).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    suffix = path.suffix.lower()
    all_chunks: list[DocChunk] = []

    if suffix == ".pdf":
        reader = PdfReader(str(path))
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            all_chunks.extend(_chunk_text(text, page=page_num))
    elif suffix in {".txt", ".md", ".csv", ".json", ".log"}:
        text = path.read_text(encoding="utf-8", errors="ignore")
        all_chunks.extend(_chunk_text(text, page=None))
    else:
        raise ValueError(
            f"Unsupported file type '{suffix}'. Supported: .pdf, .txt, .md, .csv, .json, .log"
        )

    if not all_chunks:
        raise ValueError(
            "No extractable text found in this document (if it is a scanned PDF, OCR is needed)."
        )
    return all_chunks


def load_models():
    """Load the locally downloaded generator LLM and optional embedding model."""
    if not LLM_DIR.exists():
        raise FileNotFoundError(
            f"Downloaded model folder not found at {LLM_DIR}. Run 'python model.py' first."
        )

    tokenizer = AutoTokenizer.from_pretrained(str(LLM_DIR), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(LLM_DIR),
        local_files_only=True,
        dtype=torch.bfloat16,
    )
    model.eval()

    embedder = None
    if EMBED_DIR.exists():
        from sentence_transformers import SentenceTransformer

        embedder = SentenceTransformer(str(EMBED_DIR))

    return tokenizer, model, embedder


def generate_answer(
    tokenizer: Any,
    model: Any,
    index: DocumentIndex,
    question: str,
    stream: bool = True,
) -> str:
    """Retrieve relevant document chunks and generate an answer locally."""
    retrieved = index.retrieve(question)
    context_parts = []
    for chunk in retrieved:
        label = f"[Page {chunk.page}]" if chunk.page is not None else "[Document]"
        context_parts.append(f"{label} {chunk.text}")
    context = "\n\n".join(context_parts)

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful document assistant. Answer the user's question using ONLY "
                "the provided document context. Cite page numbers when available. If the answer "
                "is not in the context, say that the document does not contain that information."
            ),
        },
        {
            "role": "user",
            "content": f"Document Context:\n{context}\n\nQuestion: {question}",
        },
    ]

    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt_text, return_tensors="pt")
    streamer = (
        TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        if stream
        else None
    )

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=180,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            streamer=streamer,
        )

    generated_ids = output_ids[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def main() -> None:
    print(f"Loading local RAG model from {LLM_DIR}...")
    tokenizer, model, embedder = load_models()
    retriever_mode = "BAAI/bge-small-en-v1.5" if embedder is not None else "TF-IDF fallback"
    print(f"Model loaded (retriever: {retriever_mode}).\n")

    exit_words = {"exit", "quit", "q", "done"}

    while True:
        doc_input = input("Enter document path (.pdf/.txt/.md) or 'exit': ").strip().strip('"')
        if doc_input.lower() in exit_words:
            break
        if not doc_input:
            continue

        try:
            print("Indexing document...")
            chunks = load_document_chunks(doc_input)
            index = DocumentIndex(chunks, embedder=embedder)
            print(f"Indexed {len(chunks)} chunks.\n")
        except Exception as exc:
            print(f"Error: {exc}\n")
            continue

        print("Ask questions (or type 'change' to switch document, 'done'/'exit' to quit).")
        while True:
            question = input("\nQuestion: ").strip()
            if not question:
                continue
            if question.lower() in exit_words:
                return
            if question.lower() == "change":
                print()
                break

            print("Answer: ", end="", flush=True)
            generate_answer(tokenizer, model, index, question, stream=True)


if __name__ == "__main__":
    main()
