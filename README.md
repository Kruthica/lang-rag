# Lang-RAG

A Retrieval-Augmented Generation (RAG) system built with React 18, TypeScript, Vite, FastAPI, a JSON-backed vector store, and Hugging Face Inference API. Upload PDFs, retrieve page-aware passages, and ask questions with source-grounded answers.

---

## Features

### Document Management

* Upload single or multiple PDF documents
* Automatic PDF text extraction
* Document listing and deletion
* Persistent document storage

### RAG Pipeline

* PDF parsing and text cleaning
* Intelligent text chunking with overlap
* Deterministic 384-dimensional hashed embeddings by default
* JSON vector storage with cosine-similarity search
* Metadata-aware document indexing
* Startup re-indexing from registered PDFs if the vector file is missing

### Conversational AI

* Context-aware question answering
* Source-grounded responses
* Conversation history support
* Server-Sent Events (SSE) answer delivery
* Confidence-based document retrieval

### Modern Frontend

* React 18 + TypeScript + Vite
* Responsive UI
* Drag-and-drop file uploads
* Real-time chat interface
* Markdown rendering
* Syntax highlighting
* Upload progress tracking

### Deployment Ready

* FastAPI backend
* Vercel frontend deployment
* Render backend deployment
* Docker support
* Environment-based configuration

---

## Tech Stack

### Backend

* FastAPI
* LangChain
* JSON vector persistence
* Hashed embeddings (384 dimensions)
* Hugging Face Inference API
* PyPDF
* Uvicorn

### Frontend

* React
* Vite
* Axios
* Tailwind CSS
* Framer Motion

### Vector Store

* `vectorstore/vectors.json`
* Cosine similarity with term-overlap filtering

---
## Screenshot 
<img width="1907" height="912" alt="image" src="https://github.com/user-attachments/assets/478b32b8-a053-4caf-9171-475ee23d0fa0" />

## Project Structure

```text
lang-rag/
│
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── core/
│   │   ├── models/
│   │   ├── services/
│   │   └── utils/
│   │
│   ├── uploads/
│   ├── vectorstore/
│   ├── requirements.txt
│   └── main.py
│
├── frontend/
│   ├── src/
│   ├── public/
│   ├── package.json
│   └── vite.config.js
│
├── docker-compose.yml
├── .env.example
└── README.md
```

---

## Installation

### Clone Repository

```bash
git clone https://github.com/Kruthica/lang-rag.git
cd lang-rag
```

---

## Backend Setup

```bash
cd backend

python -m venv .venv
```

### Activate Environment

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Configure Environment

Create a `.env` file inside the backend folder:

```env
HF_TOKEN=your_huggingface_token

UPLOAD_DIR=uploads
CHROMA_DB_DIR=vectorstore

CORS_ORIGINS=http://localhost:5173,http://localhost:5174
```

### Run Backend

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Backend API:

```text
http://localhost:8000
```

Swagger Documentation:

```text
http://localhost:8000/docs
```

---

## Frontend Setup

```bash
cd frontend

npm install
npm run dev
```

Frontend:

```text
http://localhost:5173
```

---

## API Endpoints

### Health Check

```http
GET /health
```

### Upload Documents

```http
POST /upload
```

### Ask Questions

```http
POST /ask
```

### Streaming Answers

```http
POST /ask/stream
```

### List Documents

```http
GET /documents
```

Use `GET /documents?include_chunks=true` to include stored chunk text and metadata.

### Delete Document

```http
DELETE /documents/{document_id}
```

---

## Example Requests

### Upload PDF

```bash
curl -X POST http://localhost:8000/upload \
-F "files=@sample.pdf"
```

### Ask Question

```bash
curl -X POST http://localhost:8000/ask \
-H "Content-Type: application/json" \
-d '{
  "question":"Summarize this document",
  "history":[]
}'
```

### Get Documents

```bash
curl http://localhost:8000/documents
```

---

## Deployment

### Frontend (Vercel)

Create a Vercel project from this repository. Use one of these two equivalent
project configurations:

1. **Recommended:** set Vercel **Root Directory** to `frontend`, leave the
   install command empty, use `npm run build`, and use `dist` as the output
   directory. `frontend/vercel.json` supplies these defaults.
2. Keep the Root Directory as the repository root and use the root
   `vercel.json`, which installs and builds the frontend workspace and publishes
   `frontend/dist`.

Set this environment variable for Production, Preview, and Development:

```env
VITE_API_URL=https://your-backend-url.onrender.com
```

After saving the project settings, redeploy from the Vercel dashboard or CLI:

```bash
vercel --prod
```

### Backend (Render)

The included `render.yaml` provisions the FastAPI web service with `/health` as
its health check. Set these secrets/values in the Render dashboard:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL_ID=openai/gpt-oss-120b
GROQ_FALLBACK_MODEL_ID=qwen/qwen3.8-27b
HF_TOKEN=optional_huggingface_token
EMBEDDING_PROVIDER=hash
CORS_ORIGINS=https://your-project.vercel.app
```

`hash` is the default lightweight embedding provider and is suitable for
Render's free instance. Set `EMBEDDING_PROVIDER=local` only locally or when
installing `requirements-local.txt`. Answers stream from Groq's OpenAI-compatible
API (`openai/gpt-oss-120b`, fallback `qwen/qwen3.8-27b`) with optional Hugging
Face Inference fallback. Transient inference failures are retried once per model
before switching to the fallback. If the vector file is missing at startup while
registered PDF uploads are still present, the backend rebuilds the index from
those uploads.

The service uses:

```bash
uvicorn main:app --host 0.0.0.0 --port $PORT
```

Render's free filesystem is ephemeral. Uploaded PDFs and the local vector
store will be lost on redeploys, restarts, or instance replacement. For
persistent data, attach a paid Render persistent disk and set:

```env
UPLOAD_DIR=/var/data/uploads
CHROMA_DB_DIR=/var/data/vectorstore
```

Deploy the backend first, verify `https://your-backend-url.onrender.com/health`,
then put that URL in Vercel's `VITE_API_URL`. Keep `CORS_ORIGINS` restricted to
the exact Vercel origin(s); do not use `*` with credentials enabled.

---

## Future Improvements

* Hybrid search (vector + keyword)
* Reranking pipelines
* OCR support for scanned PDFs
* Multi-user authentication
* Role-based document access
* Citation highlighting
* Document collections and folders
* Voice-based interactions

---

## License

MIT License

---

## Author

**Kruthica**

Built as a production-focused Retrieval-Augmented Generation system for document intelligence and conversational knowledge retrieval.
