import os
import time
import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from supabase import create_client

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
load_dotenv(PROJECT_DIR / ".env")
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip()
SUPABASE_SERVICE_ROLE_KEY = (
    os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    or os.getenv("SUPABASE_KEY", "").strip()
)
COHERE_API_KEY = os.getenv("COHERE_API_KEY", "").strip()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()

EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", os.getenv("EMBED_MODEL", "gemini-embedding-001")).strip()
EMBED_DIMENSIONS = int(os.getenv("EMBED_DIMENSIONS", "1536"))
COHERE_RERANK_MODEL = os.getenv("COHERE_RERANK_MODEL", "rerank-v3.5").strip()
DEFAULT_OPENROUTER_MODEL = os.getenv("DEFAULT_OPENROUTER_MODEL", "openai/gpt-4o-mini").strip()

APP_TITLE = "전북특별자치도교육청 복무 RAG"

RECOMMENDED_MODELS = [
    {"id": "openai/gpt-4o-mini", "name": "OpenAI GPT-4o mini", "note": "빠르고 무난"},
    {"id": "openai/gpt-4.1-mini", "name": "OpenAI GPT-4.1 mini", "note": "문서 답변용 무난"},
    {"id": "google/gemini-2.0-flash-001", "name": "Gemini 2.0 Flash", "note": "빠른 비교용"},
    {"id": "anthropic/claude-3.5-haiku", "name": "Claude 3.5 Haiku", "note": "간결한 답변"},
    {"id": "qwen/qwen-2.5-72b-instruct", "name": "Qwen 2.5 72B Instruct", "note": "오픈모델 계열"},
    {"id": "meta-llama/llama-3.1-70b-instruct", "name": "Llama 3.1 70B Instruct", "note": "오픈모델 계열"},
]

app = FastAPI(title=APP_TITLE)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory="static"), name="static")


class CompareRequest(BaseModel):
    question: str = Field(..., min_length=1)
    model: str = Field(default=DEFAULT_OPENROUTER_MODEL)
    naive_top_k: int = Field(default=5, ge=1, le=20)
    advanced_candidate_k: int = Field(default=20, ge=2, le=100)
    advanced_top_k: int = Field(default=5, ge=1, le=20)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=900, ge=100, le=4000)


@dataclass
class PipelineSpec:
    key: str
    title: str
    table: str
    rpc_name: str
    mode: str  # naive | advanced


PIPELINES = [
    PipelineSpec(
        key="bokmu_semantic_naive",
        title="복무 시맨틱 청크 · Naive RAG",
        table="bokmu_documents_semantic_20260708",
        rpc_name="match_bokmu_semantic_20260708",
        mode="naive",
    ),
    PipelineSpec(
        key="bokmu_semantic_advanced",
        title="복무 시맨틱 청크 · Advanced RAG",
        table="bokmu_documents_semantic_20260708",
        rpc_name="match_bokmu_semantic_20260708",
        mode="advanced",
    ),
    PipelineSpec(
        key="bokmu_hierarchical_naive",
        title="복무 계층형 청크 · Naive RAG",
        table="bokmu_documents_hierarchical_20260708",
        rpc_name="match_bokmu_hierarchical_20260708",
        mode="naive",
    ),
    PipelineSpec(
        key="bokmu_hierarchical_advanced",
        title="복무 계층형 청크 · Advanced RAG",
        table="bokmu_documents_hierarchical_20260708",
        rpc_name="match_bokmu_hierarchical_20260708",
        mode="advanced",
    ),
]


def require_env() -> None:
    missing = []
    if not GEMINI_API_KEY:
        missing.append("GEMINI_API_KEY")
    if not SUPABASE_URL:
        missing.append("SUPABASE_URL")
    if not SUPABASE_SERVICE_ROLE_KEY:
        missing.append("SUPABASE_SERVICE_ROLE_KEY")
    if not OPENROUTER_API_KEY:
        missing.append("OPENROUTER_API_KEY")
    if missing:
        raise HTTPException(
            status_code=500,
            detail=f".env에 필수 값이 없습니다: {', '.join(missing)}",
        )


def get_clients() -> Any:
    require_env()
    supabase = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)
    return supabase


async def build_query_embedding(question: str) -> List[float]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{EMBED_MODEL}:embedContent"
    payload = {
        "model": f"models/{EMBED_MODEL}",
        "taskType": "RETRIEVAL_QUERY",
        "outputDimensionality": EMBED_DIMENSIONS,
        "content": {"parts": [{"text": question}]},
    }
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": GEMINI_API_KEY,
    }
    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(url, json=payload, headers=headers)
    if response.status_code >= 400:
        raise RuntimeError(f"Gemini embedding 오류({response.status_code}): {response.text[:500]}")
    data = response.json()
    values = (data.get("embedding") or {}).get("values")
    if not values:
        embeddings = data.get("embeddings") or []
        if embeddings:
            values = embeddings[0].get("values")
    if not values:
        raise RuntimeError(f"Gemini embedding 응답을 해석하지 못했습니다: {str(data)[:300]}")
    return values


def normalize_row(row: Dict[str, Any], rank: int) -> Dict[str, Any]:
    metadata = row.get("metadata") or {}
    content = row.get("content") or ""
    return {
        "id": str(row.get("id", "")),
        "rank": rank,
        "rank_before": rank,
        "content": content,
        "content_preview": content[:450],
        "metadata": metadata,
        "source_path": metadata.get("source_path") or metadata.get("path") or metadata.get("source") or "",
        "article_no": metadata.get("article_no") or "",
        "article_title": metadata.get("article_title") or "",
        "similarity": row.get("similarity"),
        "rerank_score": None,
    }


def retrieve_from_supabase(
    supabase: Any,
    rpc_name: str,
    query_embedding: List[float],
    match_count: int,
) -> List[Dict[str, Any]]:
    try:
        response = supabase.rpc(
            rpc_name,
            {
                "query_embedding": query_embedding,
                "match_count": match_count,
                "filter": {},
            },
        ).execute()
    except Exception as exc:
        raise RuntimeError(
            f"Supabase RPC 호출 실패: {rpc_name}. "
            "setup_supabase.sql을 SQL Editor에서 먼저 실행했는지 확인하세요. "
            f"원인: {exc}"
        ) from exc

    rows = response.data or []
    return [normalize_row(row, idx + 1) for idx, row in enumerate(rows)]


async def rerank_with_cohere(question: str, docs: List[Dict[str, Any]], top_k: int) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    if not COHERE_API_KEY:
        # 키가 없으면 advanced도 후보 검색 순서 그대로 반환하되 경고 표시
        return docs[:top_k], "COHERE_API_KEY가 없어 rerank 없이 vector 검색 순서를 그대로 사용했습니다."

    documents_for_rerank = []
    for doc in docs:
        prefix = doc.get("source_path") or ""
        documents_for_rerank.append(f"{prefix}\n\n{doc.get('content', '')}".strip())

    payload = {
        "model": COHERE_RERANK_MODEL,
        "query": question,
        "documents": documents_for_rerank,
        "top_n": min(top_k, len(documents_for_rerank)),
    }
    headers = {
        "Authorization": f"Bearer {COHERE_API_KEY}",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post("https://api.cohere.com/v2/rerank", json=payload, headers=headers)

    if response.status_code >= 400:
        return docs[:top_k], f"Cohere rerank 실패({response.status_code}): {response.text[:300]}"

    data = response.json()
    results = data.get("results", [])
    reranked_docs = []
    for new_rank, item in enumerate(results, start=1):
        original_index = item.get("index")
        if original_index is None or original_index >= len(docs):
            continue
        copied = dict(docs[original_index])
        copied["rank"] = new_rank
        copied["rank_after"] = new_rank
        copied["rank_before"] = docs[original_index].get("rank_before", original_index + 1)
        copied["rerank_score"] = item.get("relevance_score")
        reranked_docs.append(copied)

    return reranked_docs[:top_k], None


def context_label(doc: Dict[str, Any], idx: int) -> str:
    metadata = doc.get("metadata") or {}
    source_path = doc.get("source_path") or metadata.get("source_path") or ""
    article_no = metadata.get("article_no") or doc.get("article_no") or ""
    article_title = metadata.get("article_title") or doc.get("article_title") or ""
    label_parts = []
    if source_path:
        label_parts.append(source_path)
    else:
        if article_no:
            label_parts.append(article_no)
        if article_title:
            label_parts.append(article_title)
    if not label_parts:
        label_parts.append(f"문서 ID {doc.get('id')}")
    return f"[근거{idx}] " + " / ".join(label_parts)


def build_context(docs: List[Dict[str, Any]]) -> str:
    chunks = []
    for idx, doc in enumerate(docs, start=1):
        chunks.append(
            f"{context_label(doc, idx)}\n"
            f"similarity={doc.get('similarity')} rerank_score={doc.get('rerank_score')}\n"
            f"{doc.get('content', '')}"
        )
    return "\n\n---\n\n".join(chunks)


async def generate_answer_with_openrouter(
    question: str,
    docs: List[Dict[str, Any]],
    model: str,
    temperature: float,
    max_tokens: int,
    pipeline_title: str,
) -> Dict[str, Any]:
    if not docs:
        return {
            "answer": "검색된 근거 문서가 없어 답변을 생성하지 않았습니다.",
            "usage": None,
            "error": None,
        }

    context = build_context(docs)
    system_prompt = (
        "당신은 전북특별자치도교육청 학교행정업무 길라잡이 제4편 복무 내용을 근거로 답변하는 학교행정 업무 도우미입니다. "
        "반드시 제공된 길라잡이 근거 안에서만 답변하세요. "
        "근거가 부족하면 부족하다고 말하세요. "
        "답변에는 가능한 한 [근거1], [근거2]처럼 근거 번호를 표시하세요. "
        "학교 현장에서 담당자가 바로 확인할 수 있도록 절차, 기간, 증빙서류, 유의사항을 구분해 답변하세요. "
        "과장하거나 길라잡이에 없는 내용을 추정하지 마세요."
    )
    user_prompt = f"""
파이프라인: {pipeline_title}

질문:
{question}

검색 근거:
{context}

요청:
1. 질문에 대한 답을 5~10문장으로 작성하세요.
2. 길라잡이의 핵심 절차, 기간, 증빙서류 또는 유의사항 근거를 함께 표시하세요.
3. 근거가 불충분한 부분은 명확히 구분하세요.
""".strip()

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:8000",
        "X-Title": "Jeonbuk Education Bokmu Chatbot",
    }

    async with httpx.AsyncClient(timeout=120) as client:
        response = await client.post("https://openrouter.ai/api/v1/chat/completions", json=payload, headers=headers)

    if response.status_code >= 400:
        return {
            "answer": "",
            "usage": None,
            "error": f"OpenRouter 오류({response.status_code}): {response.text[:500]}",
        }

    data = response.json()
    try:
        answer = data["choices"][0]["message"]["content"]
    except Exception:
        answer = str(data)[:1000]
    return {
        "answer": answer,
        "usage": data.get("usage"),
        "error": None,
    }


async def run_pipeline(
    spec: PipelineSpec,
    question: str,
    query_embedding: List[float],
    supabase: Any,
    model: str,
    naive_top_k: int,
    advanced_candidate_k: int,
    advanced_top_k: int,
    temperature: float,
    max_tokens: int,
) -> Dict[str, Any]:
    start = time.perf_counter()
    warnings = []
    error = None

    try:
        if spec.mode == "naive":
            retrieved = retrieve_from_supabase(supabase, spec.rpc_name, query_embedding, naive_top_k)
            final_docs = retrieved
            candidate_count = len(retrieved)
        else:
            candidates = retrieve_from_supabase(supabase, spec.rpc_name, query_embedding, advanced_candidate_k)
            final_docs, warning = await rerank_with_cohere(question, candidates, advanced_top_k)
            if warning:
                warnings.append(warning)
            candidate_count = len(candidates)

        answer_payload = await generate_answer_with_openrouter(
            question=question,
            docs=final_docs,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            pipeline_title=spec.title,
        )
        if answer_payload.get("error"):
            error = answer_payload["error"]

    except Exception as exc:
        final_docs = []
        candidate_count = 0
        answer_payload = {"answer": "", "usage": None, "error": str(exc)}
        error = str(exc)

    elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
    return {
        "key": spec.key,
        "title": spec.title,
        "table": spec.table,
        "mode": spec.mode,
        "answer": answer_payload.get("answer", ""),
        "usage": answer_payload.get("usage"),
        "sources": final_docs,
        "source_count": len(final_docs),
        "candidate_count": candidate_count,
        "elapsed_ms": elapsed_ms,
        "warnings": warnings,
        "error": error,
    }


@app.get("/")
def index() -> FileResponse:
    return FileResponse("static/index.html")


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "ok": True,
        "env": {
            "GEMINI_API_KEY": bool(GEMINI_API_KEY),
            "SUPABASE_URL": bool(SUPABASE_URL),
            "SUPABASE_SERVICE_ROLE_KEY": bool(SUPABASE_SERVICE_ROLE_KEY),
            "COHERE_API_KEY": bool(COHERE_API_KEY),
            "OPENROUTER_API_KEY": bool(OPENROUTER_API_KEY),
        },
        "embed_model": EMBED_MODEL,
        "cohere_rerank_model": COHERE_RERANK_MODEL,
        "default_openrouter_model": DEFAULT_OPENROUTER_MODEL,
    }


@app.get("/api/models")
async def models() -> Dict[str, Any]:
    # 기본 추천 모델을 항상 반환하고, OpenRouter API 키가 있으면 일부 모델 목록도 함께 반환합니다.
    fetched: List[Dict[str, Any]] = []
    fetch_error = None
    if OPENROUTER_API_KEY:
        try:
            headers = {"Authorization": f"Bearer {OPENROUTER_API_KEY}"}
            async with httpx.AsyncClient(timeout=30) as client:
                response = await client.get("https://openrouter.ai/api/v1/models", headers=headers)
            if response.status_code < 400:
                data = response.json().get("data", [])
                for item in data[:300]:
                    fetched.append({
                        "id": item.get("id"),
                        "name": item.get("name") or item.get("id"),
                        "context_length": item.get("context_length"),
                        "pricing": item.get("pricing"),
                    })
            else:
                fetch_error = f"OpenRouter 모델 목록 조회 실패({response.status_code})"
        except Exception as exc:
            fetch_error = str(exc)

    return {
        "recommended": RECOMMENDED_MODELS,
        "fetched": fetched,
        "default": DEFAULT_OPENROUTER_MODEL,
        "error": fetch_error,
    }


@app.post("/api/compare")
async def compare(req: CompareRequest) -> Dict[str, Any]:
    supabase = get_clients()
    total_start = time.perf_counter()

    embed_start = time.perf_counter()
    try:
        query_embedding = await build_query_embedding(req.question)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gemini embedding 생성 실패: {exc}") from exc
    embedding_ms = round((time.perf_counter() - embed_start) * 1000, 1)

    tasks = [
        run_pipeline(
            spec=spec,
            question=req.question,
            query_embedding=query_embedding,
            supabase=supabase,
            model=req.model,
            naive_top_k=req.naive_top_k,
            advanced_candidate_k=req.advanced_candidate_k,
            advanced_top_k=req.advanced_top_k,
            temperature=req.temperature,
            max_tokens=req.max_tokens,
        )
        for spec in PIPELINES
    ]
    results = await asyncio.gather(*tasks)

    total_ms = round((time.perf_counter() - total_start) * 1000, 1)
    return {
        "question": req.question,
        "model": req.model,
        "embedding_model": EMBED_MODEL,
        "cohere_rerank_model": COHERE_RERANK_MODEL,
        "params": {
            "naive_top_k": req.naive_top_k,
            "advanced_candidate_k": req.advanced_candidate_k,
            "advanced_top_k": req.advanced_top_k,
            "temperature": req.temperature,
            "max_tokens": req.max_tokens,
        },
        "timing": {
            "embedding_ms": embedding_ms,
            "total_ms": total_ms,
        },
        "results": results,
    }
