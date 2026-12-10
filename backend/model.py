from pathlib import Path

from huggingface_hub import snapshot_download

BASE_DIR = Path(__file__).resolve().parent

LLM_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
LLM_SAVE_DIR = BASE_DIR / "downloaded_rag_model"

EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBED_SAVE_DIR = BASE_DIR / "downloaded_embed_model"


def download_models() -> None:
    """Download the local RAG generator and embedding models."""
    print(f"Downloading generator model: {LLM_MODEL_NAME} ...")
    snapshot_download(repo_id=LLM_MODEL_NAME, local_dir=str(LLM_SAVE_DIR))
    print(f"Generator model saved in: {LLM_SAVE_DIR}\n")

    print(f"Downloading embedding model: {EMBED_MODEL_NAME} ...")
    snapshot_download(repo_id=EMBED_MODEL_NAME, local_dir=str(EMBED_SAVE_DIR))
    print(f"Embedding model saved in: {EMBED_SAVE_DIR}")


if __name__ == "__main__":
    download_models()
