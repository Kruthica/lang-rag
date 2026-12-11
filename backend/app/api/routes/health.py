from fastapi import APIRouter

from app.core.config import get_settings
from app.models.schemas import HealthResponse
from app.services.embedding_service import active_embedding_provider_id
from app.services.rag_service import HF_FALLBACK_MODEL_ID, HF_MODEL_ID

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    settings = get_settings()
    hf_model = settings.hf_model_id.strip() or HF_MODEL_ID
    hf_fallback = settings.hf_fallback_model_id.strip() or HF_FALLBACK_MODEL_ID
    groq_ok = settings.groq_configured
    if groq_ok:
        llm_provider = "groq" if settings.resolved_llm_base_url else "openai"
        llm_model = settings.groq_model_id.strip() or "openai/gpt-oss-120b"
    elif settings.hf_token.strip():
        llm_provider = "huggingface"
        llm_model = hf_model
    elif settings.enable_local_llm_fallback:
        llm_provider = "local"
        llm_model = "Qwen/Qwen2.5-1.5B-Instruct"
    else:
        llm_provider = "none"
        llm_model = hf_model

    return HealthResponse(
        status="ok",
        hf_configured=bool(settings.hf_token),
        hf_model=hf_model,
        hf_fallback_model=hf_fallback,
        groq_configured=groq_ok,
        llm_provider=llm_provider,
        llm_model=llm_model,
        embedding_provider=active_embedding_provider_id(settings),
    )
