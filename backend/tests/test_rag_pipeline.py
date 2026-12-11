import asyncio
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI, UploadFile
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from pypdf import PdfWriter
from starlette.datastructures import Headers

from app.core.config import Settings
from app.api.routes import ask, documents, upload
from app.models.schemas import AskResponse, ChatMessage
from app.services.embedding_service import HashEmbeddings
from app.services.ingest_service import IngestService
from app.services.pdf_loader import PDFLoadError, load_pdf
from app.services.rag_service import RAGService, SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
from app.services.vector_store import VectorStoreService
from app.utils.file_utils import add_document_record, load_registry


def make_text_pdf(pages: list[str]) -> bytes:
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        (
            f"<< /Type /Pages /Kids [{' '.join(f'{3 + 2 * i} 0 R' for i in range(len(pages)))}] "
            f"/Count {len(pages)} >>"
        ).encode(),
    ]
    for index, text in enumerate(pages):
        page_id = 3 + 2 * index
        content_id = page_id + 1
        stream = (
            f"BT /F1 12 Tf 50 750 Td ({text}) Tj ET".encode("ascii")
        )
        objects.extend(
            [
                (
                    f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                    f"/Resources << /Font << /F1 {3 + 2 * len(pages)} 0 R >> >> "
                    f"/Contents {content_id} 0 R >>"
                ).encode(),
                b"<< /Length "
                + str(len(stream)).encode()
                + b" >>\nstream\n"
                + stream
                + b"\nendstream",
            ]
        )
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for object_id, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{object_id} 0 obj\n".encode())
        pdf.extend(body)
        pdf.extend(b"\nendobj\n")
    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode())
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode())
    pdf.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n".encode()
    )
    return bytes(pdf)


def upload_file(name: str, content: bytes, content_type: str = "application/pdf"):
    return UploadFile(
        file=io.BytesIO(content),
        filename=name,
        headers=Headers({"content-type": content_type}),
    )


class RagPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        self.settings = Settings(
            _env_file=None,
            upload_dir=str(root / "uploads"),
            chroma_db_dir=str(root / "vectors"),
            hf_token="",
            openai_api_key="",
            groq_api_key="",
            embedding_provider="hash",
        )
        self.embeddings = HashEmbeddings()

    def tearDown(self):
        self.temporary.cleanup()

    def test_hash_embeddings_are_deterministic_and_dimension_compatible(self):
        text = "Paris is the capital of France"
        document_vector = self.embeddings.embed_documents([text])[0]
        query_vector = self.embeddings.embed_query(text)
        self.assertEqual(document_vector, query_vector)
        self.assertEqual(len(document_vector), HashEmbeddings.dimensions)

    def test_upload_extracts_pages_indexes_chunks_and_deduplicates_content(self):
        service = IngestService(self.settings)
        pdf = make_text_pdf(
            ["Paris is the capital of France.", "The Eiffel Tower is in Paris."]
        )
        first_id, filename, chunk_count = asyncio.run(
            service.process_upload(upload_file("facts.pdf", pdf))
        )
        self.assertEqual(filename, "facts.pdf")
        self.assertGreaterEqual(chunk_count, 2)

        pages = load_pdf(
            Path(load_registry(Path(self.settings.upload_dir))[0]["stored_path"]),
            first_id,
            filename,
        )
        self.assertEqual([page.metadata["page"] for page in pages], [1, 2])
        self.assertIn("Paris", pages[0].page_content)

        duplicate_id, _, duplicate_chunks = asyncio.run(
            service.process_upload(upload_file("renamed-copy.pdf", pdf))
        )
        self.assertEqual(first_id, duplicate_id)
        self.assertEqual(chunk_count, duplicate_chunks)
        self.assertEqual(len(load_registry(Path(self.settings.upload_dir))), 1)

        matches = service.vector_store.similarity_search_with_score(
            "capital France Paris", k=2
        )
        self.assertTrue(matches)
        self.assertEqual(matches[0][0].metadata["document_id"], first_id)

    def test_invalid_and_corrupted_pdfs_are_rejected_without_registry_entries(self):
        service = IngestService(self.settings)
        with self.assertRaises(PDFLoadError):
            asyncio.run(service.process_upload(upload_file("not.pdf", b"no pdf")))
        with self.assertRaises(PDFLoadError):
            asyncio.run(
                service.process_upload(
                    upload_file("wrong-type.pdf", b"%PDF-1.4", "text/plain")
                )
            )
        with self.assertRaises(PDFLoadError):
            asyncio.run(
                service.process_upload(
                    upload_file("corrupt.pdf", b"%PDF-this is not a valid PDF")
                )
            )
        self.assertEqual(load_registry(Path(self.settings.upload_dir)), [])
        self.assertEqual(list(Path(self.settings.upload_dir).glob("*.pdf")), [])

    def test_password_protected_and_textless_pdfs_are_rejected(self):
        encrypted_writer = PdfWriter()
        encrypted_writer.add_blank_page(width=200, height=200)
        encrypted_writer.encrypt("secret")
        encrypted_pdf = io.BytesIO()
        encrypted_writer.write(encrypted_pdf)
        encrypted_path = Path(self.temporary.name) / "encrypted.pdf"
        encrypted_path.write_bytes(encrypted_pdf.getvalue())

        with self.assertRaisesRegex(PDFLoadError, "Password-protected"):
            load_pdf(encrypted_path, "encrypted", "encrypted.pdf")

        blank_writer = PdfWriter()
        blank_writer.add_blank_page(width=200, height=200)
        blank_pdf = io.BytesIO()
        blank_writer.write(blank_pdf)
        blank_path = Path(self.temporary.name) / "blank.pdf"
        blank_path.write_bytes(blank_pdf.getvalue())
        with self.assertRaisesRegex(PDFLoadError, "no extractable text"):
            load_pdf(blank_path, "blank", "blank.pdf")

    def test_upload_size_limit_is_enforced_and_partial_file_removed(self):
        self.settings.max_upload_size_bytes = 12
        service = IngestService(self.settings)
        with self.assertRaisesRegex(PDFLoadError, "exceeds"):
            asyncio.run(
                service.process_upload(
                    upload_file("large.pdf", b"%PDF-1.4" + b"x" * 20)
                )
            )
        self.assertEqual(list(Path(self.settings.upload_dir).glob("*.pdf")), [])

    def test_retrieval_only_returns_relevant_context_and_reports_no_match(self):
        store = VectorStoreService(self.settings)
        store.add_documents(
            [
                Document(
                    page_content="The capital of France is Paris.",
                    metadata={"source": "facts.pdf", "document_id": "doc-1", "page": 1},
                )
            ]
        )
        rag = RAGService(self.settings, vector_store=store)
        response = asyncio.run(
            rag.ask("What is the capital of France?", [ChatMessage(role="user", content="Hi")])
        )
        self.assertIn("France", response.answer)
        self.assertTrue(response.sources)

        unrelated = asyncio.run(rag.ask("What is the mass of Jupiter?"))
        self.assertEqual(
            unrelated.answer,
            "The provided documents do not contain information about that.",
        )
        self.assertFalse(unrelated.sources)

    def test_grounding_prompt_limits_history_to_intent_and_requires_exact_refusal(self):
        self.assertIn("Chat history is for intent and resolving references only", SYSTEM_PROMPT)
        self.assertIn("Do not merge unrelated chunks", SYSTEM_PROMPT)
        self.assertIn(
            '"The provided documents do not contain information about that."',
            SYSTEM_PROMPT,
        )
        self.assertIn("Chat History (intent only; not evidence)", USER_PROMPT_TEMPLATE)

    def test_startup_rebuilds_empty_vector_store_from_registered_uploads(self):
        service = IngestService(self.settings)
        pdf_path, content_hash = asyncio.run(
            service.save_upload(upload_file("facts.pdf", make_text_pdf(["The capital of France is Paris."])))
        )
        document_id, chunk_count = service.ingest_file(pdf_path, "facts.pdf")
        add_document_record(
            Path(self.settings.upload_dir),
            filename="facts.pdf",
            stored_path=str(pdf_path),
            chunk_count=chunk_count,
            document_id=document_id,
            content_hash=content_hash,
        )
        service.vector_store.store_path.unlink()

        rebuilt = IngestService(self.settings).rebuild_index_if_empty()

        self.assertGreater(rebuilt, 0)
        self.assertTrue(VectorStoreService(self.settings).has_documents())

    def test_vector_data_reloads_and_deletes_across_service_instances(self):
        first_store = VectorStoreService(self.settings)
        first_store.add_documents(
            [
                Document(
                    page_content="A sufficiently useful passage",
                    metadata={"document_id": "doc-2", "source": "two.pdf"},
                )
            ]
        )
        second_store = VectorStoreService(self.settings)
        self.assertTrue(second_store.document_already_indexed("doc-2"))
        second_store.delete_by_document_id("doc-2")
        self.assertFalse(first_store.has_documents())

    def test_multiple_documents_and_followup_history_retrieve_their_sources(self):
        store = VectorStoreService(self.settings)
        store.add_documents(
            [
                Document(
                    page_content="Paris is the capital of France.",
                    metadata={"document_id": "france", "source": "france.pdf", "page": 1},
                ),
                Document(
                    page_content="Berlin is the capital of Germany.",
                    metadata={"document_id": "germany", "source": "germany.pdf", "page": 1},
                ),
            ]
        )
        rag = RAGService(self.settings, vector_store=store)
        comparison, sources = rag.retrieve("Compare the capital cities Paris and Berlin")
        self.assertIn("France", comparison)
        self.assertIn("Germany", comparison)
        self.assertEqual({source.filename for source in sources}, {"france.pdf", "germany.pdf"})

        followup, followup_sources = rag.retrieve(
            "What about Germany?",
            history=[ChatMessage(role="user", content="Tell me the capital of France")],
        )
        self.assertIn("Germany", followup)
        self.assertEqual({source.filename for source in followup_sources}, {"germany.pdf"})

    def test_summary_request_retrieves_document_context_across_chunks(self):
        store = VectorStoreService(self.settings)
        store.add_documents(
            [
                Document(
                    page_content=f"The report describes project milestone {year}.",
                    metadata={
                        "document_id": "summary",
                        "source": "report.pdf",
                        "page": page,
                    },
                )
                for page, year in enumerate(range(2023, 2035), start=1)
            ]
        )
        rag = RAGService(self.settings, vector_store=store)

        context, sources = rag.retrieve("Summarize this document")

        self.assertIn("2023", context)
        self.assertIn("2034", context)
        self.assertEqual(len(sources), 8)
        self.assertEqual({source.filename for source in sources}, {"report.pdf"})

    def test_generation_receives_retrieved_context_and_returns_model_answer(self):
        self.settings.hf_token = "test-token"
        store = VectorStoreService(self.settings)
        store.add_documents(
            [
                Document(
                    page_content="The capital of France is Paris.",
                    metadata={"document_id": "doc", "source": "facts.pdf", "page": 1},
                )
            ]
        )
        rag = RAGService(self.settings, vector_store=store)

        class FakeModel:
            def chat_completion(self, *, model, messages, **kwargs):
                self.asserted_model = model
                self.model = model
                self.messages = messages
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(content="The capital is Paris.")
                        )
                    ]
                )

        fake_model = FakeModel()
        rag._get_llm = lambda: fake_model
        response = asyncio.run(rag.ask("What is the capital of France?"))
        self.assertEqual(response.answer, "The capital is Paris.")
        self.assertEqual(fake_model.asserted_model, "meta-llama/Meta-Llama-3.1-8B-Instruct")
        self.assertIn("The capital of France is Paris.", fake_model.messages[1]["content"])
        self.assertTrue(response.sources)

    def test_generation_retries_primary_then_falls_back_and_parses_json_answer(self):
        self.settings.hf_token = "test-token"
        store = VectorStoreService(self.settings)
        store.add_documents(
            [
                Document(
                    page_content="The capital of France is Paris.",
                    metadata={"document_id": "doc", "source": "facts.pdf", "page": 1},
                )
            ]
        )
        rag = RAGService(self.settings, vector_store=store)

        class FakeModel:
            def __init__(self):
                self.calls = []

            def chat_completion(self, *, model, **kwargs):
                self.calls.append(model)
                if model == "meta-llama/Meta-Llama-3.1-8B-Instruct":
                    raise RuntimeError("temporary provider error")
                return {"choices": [{"message": {"content": '{"answer":"Paris."}'}}]}

        fake_model = FakeModel()
        rag._get_llm = lambda: fake_model
        with patch("app.services.rag_service.asyncio.sleep", new_callable=AsyncMock):
            response = asyncio.run(rag.ask("What is the capital of France?"))

        self.assertEqual(response.answer, "Paris.")
        self.assertEqual(
            fake_model.calls,
            [
                "meta-llama/Meta-Llama-3.1-8B-Instruct",
                "meta-llama/Meta-Llama-3.1-8B-Instruct",
                "HuggingFaceH4/zephyr-7b-beta",
            ],
        )

    def test_api_upload_list_ask_and_stream_contracts(self):
        ingest = IngestService(self.settings)
        rag = RAGService(self.settings)
        app = FastAPI()
        app.include_router(upload.router)
        app.include_router(documents.router)
        app.include_router(ask.router)

        with (
            patch.object(upload, "get_ingest_service", return_value=ingest),
            patch.object(ask, "get_rag_service", return_value=rag),
            patch.object(documents, "get_settings", return_value=self.settings),
            patch.object(
                documents,
                "get_vector_store_service",
                return_value=ingest.vector_store,
            ),
            TestClient(app) as client,
        ):
            pdf = make_text_pdf(["The capital of France is Paris."])
            uploaded = client.post(
                "/upload",
                files={"files": ("facts.pdf", pdf, "application/pdf")},
            )
            self.assertEqual(uploaded.status_code, 200)
            self.assertEqual(len(uploaded.json()["uploaded"]), 1)

            listing = client.get("/documents")
            self.assertEqual(listing.status_code, 200)
            self.assertEqual(listing.json()["documents"][0]["filename"], "facts.pdf")
            detailed_listing = client.get("/documents?include_chunks=true")
            self.assertEqual(detailed_listing.status_code, 200)
            listed_chunk = detailed_listing.json()["documents"][0]["chunks"][0]
            self.assertIn("Paris", listed_chunk["content"])
            self.assertTrue(listed_chunk["chunk_id"])
            self.assertEqual(listed_chunk["metadata"]["page"], 1)

            payload = {"question": "What is the capital of France?", "history": []}
            answer = client.post("/ask", json=payload)
            self.assertEqual(answer.status_code, 200)
            self.assertIn("Paris", answer.json()["answer"])
            self.assertTrue(answer.json()["sources"])

            with patch.object(
                rag,
                "ask",
                new=AsyncMock(
                    return_value=AskResponse(answer="x" * 170, sources=[])
                ),
            ):
                stream = client.post("/ask/stream", json=payload)
            self.assertEqual(stream.status_code, 200)
            self.assertIn('"type": "sources"', stream.text)
            self.assertEqual(stream.text.count('"type": "token"'), 3)
            self.assertIn('"type": "done"', stream.text)

    def test_document_ids_scoping_and_filename_matching(self):
        service = IngestService(self.settings)
        first_id, _, _ = asyncio.run(
            service.process_upload(
                upload_file("alpha.pdf", make_text_pdf(["Alpha discusses deadlock recovery."]))
            )
        )
        second_id, _, _ = asyncio.run(
            service.process_upload(
                upload_file("beta.pdf", make_text_pdf(["Beta discusses binary trees."]))
            )
        )
        rag = RAGService(self.settings, vector_store=service.vector_store)

        scoped_ctx, scoped_sources = rag.retrieve(
            "Summarize this document", document_ids=[second_id]
        )
        self.assertIn("binary trees", scoped_ctx)
        self.assertEqual({source.filename for source in scoped_sources}, {"beta.pdf"})

        filename_ctx, filename_sources = rag.retrieve("What does alpha.pdf cover?")
        self.assertIn("deadlock", filename_ctx)
        self.assertEqual({source.filename for source in filename_sources}, {"alpha.pdf"})

    def test_groq_chat_and_true_token_streaming(self):
        self.settings.openai_api_key = "gsk_test_key"
        store = VectorStoreService(self.settings)
        store.add_documents(
            [
                Document(
                    page_content="Dynamic deadlock detection uses wait-for graphs.",
                    metadata={"document_id": "da2", "source": "DA2.pdf", "page": 1},
                )
            ]
        )
        rag = RAGService(self.settings, vector_store=store)

        class FakeStreamClient:
            def __init__(self):
                self.models = []
                self.chat = SimpleNamespace(
                    completions=SimpleNamespace(create=self._create)
                )

            def _create(self, *, model, stream=False, **kwargs):
                self.models.append((model, stream))
                if model == "openai/gpt-oss-120b":
                    raise RuntimeError("primary temporary error")
                if stream:
                    return iter(
                        [
                            SimpleNamespace(
                                choices=[SimpleNamespace(delta=SimpleNamespace(content="Wait-for "))]
                            ),
                            SimpleNamespace(
                                choices=[SimpleNamespace(delta=SimpleNamespace(content="graphs."))]
                            ),
                        ]
                    )
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="Wait-for graphs."))]
                )

        fake_client = FakeStreamClient()
        rag._get_openai_client = lambda: fake_client

        ask_res = asyncio.run(rag.ask("What does deadlock detection use?"))
        self.assertEqual(ask_res.answer, "Wait-for graphs.")

        async def collect():
            return [
                ev
                async for ev in rag.ask_stream_events("What does deadlock detection use?")
            ]

        events = asyncio.run(collect())
        self.assertEqual(events[0]["type"], "sources")
        tokens = [ev["content"] for ev in events if ev["type"] == "token"]
        self.assertEqual(tokens, ["Wait-for ", "graphs."])
        self.assertEqual(events[-1]["type"], "done")

    def test_rebuild_index_if_empty_reindexes_on_provider_mismatch(self):
        service = IngestService(self.settings)
        pdf_path, content_hash = asyncio.run(
            service.save_upload(upload_file("facts.pdf", make_text_pdf(["Deadlock detection notes."])))
        )
        doc_id, chunk_count = service.ingest_file(pdf_path, "facts.pdf")
        add_document_record(
            Path(self.settings.upload_dir),
            filename="facts.pdf",
            stored_path=str(pdf_path),
            chunk_count=chunk_count,
            document_id=doc_id,
            content_hash=content_hash,
        )
        self.assertFalse(service.vector_store.needs_reindex())

        with patch(
            "app.services.vector_store.active_embedding_provider_id",
            return_value="local:bge-small-en-v1.5",
        ):
            self.assertTrue(service.vector_store.needs_reindex())
            with patch(
                "app.services.embedding_service.active_embedding_provider_id",
                return_value="hash",
            ):
                rebuilt = service.rebuild_index_if_empty()
                self.assertGreater(rebuilt, 0)

    def test_retrieval_mode_adjusts_strict_and_synthesis_thresholds(self):
        store = VectorStoreService(self.settings)
        store.add_documents(
            [
                Document(
                    page_content="Deadlock detection uses wait-for graphs and preemption.",
                    metadata={"document_id": "d1", "source": "os.pdf", "page": 1},
                ),
                *[
                    Document(
                        page_content=f"Section {i} notes on deadlock avoidance strategies.",
                        metadata={"document_id": "d2", "source": "extra.pdf", "page": i},
                    )
                    for i in range(1, 10)
                ],
            ]
        )
        rag = RAGService(self.settings, vector_store=store)
        _, strict_sources = rag.retrieve("deadlock", retrieval_mode="strict")
        _, synthesis_sources = rag.retrieve("deadlock", retrieval_mode="synthesis")
        self.assertLessEqual(len(strict_sources), 5)
        self.assertGreater(len(synthesis_sources), len(strict_sources))

    def test_upload_supports_txt_docx_png_and_scanned_pdf_via_ocr(self):
        from docx import Document as DocxBuilder
        from PIL import Image, ImageDraw
        from pypdf import PdfReader

        service = IngestService(self.settings)

        # 1. Plain text upload
        txt_id, txt_name, txt_chunks = asyncio.run(
            service.process_upload(
                upload_file("notes.txt", b"Vector search indexes document passages.", "text/plain")
            )
        )
        self.assertTrue(txt_id)
        self.assertEqual(txt_name, "notes.txt")
        self.assertGreaterEqual(txt_chunks, 1)

        # 2. Word .docx upload
        docx_buf = io.BytesIO()
        doc = DocxBuilder()
        doc.add_paragraph("Microprocessor architecture covers pipelining and cache memory.")
        doc.save(docx_buf)
        docx_id, docx_name, docx_chunks = asyncio.run(
            service.process_upload(
                upload_file(
                    "architecture.docx",
                    docx_buf.getvalue(),
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            )
        )
        self.assertTrue(docx_id)
        self.assertEqual(docx_name, "architecture.docx")
        self.assertGreaterEqual(docx_chunks, 1)

        # 3. Direct PNG image + image-only PDF with OCR fallback mocked cleanly
        img_buf = io.BytesIO()
        Image.new("RGB", (240, 80), color=(255, 255, 255)).save(img_buf, format="PNG")
        png_bytes = img_buf.getvalue()

        scan_pdf_buf = io.BytesIO()
        Image.new("RGB", (240, 80), color=(255, 255, 255)).save(scan_pdf_buf, format="PDF")
        # Confirm created PDF actually carries an image object for pypdf
        _ = PdfReader(io.BytesIO(scan_pdf_buf.getvalue()))

        with patch(
            "app.services.pdf_loader.extract_text_from_image_bytes",
            return_value="Scanned Chemistry Lab Manual Experiment 5 hydrolysis",
        ):
            img_id, _, img_chunks = asyncio.run(
                service.process_upload(upload_file("scan.png", png_bytes, "image/png"))
            )
            self.assertGreaterEqual(img_chunks, 1)
            self.assertTrue(service.vector_store.document_already_indexed(img_id))

            pdf_id, _, pdf_chunks = asyncio.run(
                service.process_upload(upload_file("scanned_unique.pdf", scan_pdf_buf.getvalue()))
            )
            self.assertGreaterEqual(pdf_chunks, 1)
            matches = service.vector_store.similarity_search_with_score(
                "hydrolysis experiment", k=2, document_ids=[pdf_id]
            )
            self.assertTrue(matches)
            self.assertIn("hydrolysis", matches[0][0].page_content)


if __name__ == "__main__":
    unittest.main()
