import json
import os
import sys
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv
from supabase import create_client


ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip()
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()

EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", os.getenv("EMBED_MODEL", "gemini-embedding-001")).strip()
EMBED_DIMENSIONS = int(os.getenv("EMBED_DIMENSIONS", "1536"))
BATCH_SIZE = 10
MAX_RETRIES = 3

DATASETS = [
    {
        "label": "semantic",
        "json_path": ROOT / "chunks_semantic.json",
        "table": "bokmu_documents_semantic_20260708",
    },
    {
        "label": "hierarchical",
        "json_path": ROOT / "chunks_hierarchical.json",
        "table": "bokmu_documents_hierarchical_20260708",
    },
]


def require_env() -> None:
    missing = [
        name
        for name, value in {
            "GEMINI_API_KEY": GEMINI_API_KEY,
            "SUPABASE_URL": SUPABASE_URL,
            "SUPABASE_SERVICE_ROLE_KEY": SUPABASE_SERVICE_ROLE_KEY,
        }.items()
        if not value
    ]
    if missing:
        raise ValueError(".env에 다음 값이 필요합니다: " + ", ".join(missing))


def batch_list(items, batch_size):
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def load_rows(json_path: Path) -> list[dict]:
    if not json_path.exists():
        raise FileNotFoundError(f"청크 파일이 없습니다: {json_path.name}. 먼저 build_chunks_from_pdf.py를 실행하세요.")

    data = json.loads(json_path.read_text(encoding="utf-8-sig"))
    rows = []
    for index, item in enumerate(data, start=1):
        content = str(item.get("content") or item.get("text") or "").strip()
        if not content:
            continue

        metadata = item.get("metadata") or {}
        for key in ["document_title", "chapter", "section", "article_no", "article_title", "source_path"]:
            if item.get(key) is not None and key not in metadata:
                metadata[key] = item[key]

        chunk_id = item.get("chunk_id", index)
        try:
            row_id = int(chunk_id)
        except (TypeError, ValueError):
            row_id = index

        rows.append({"id": row_id, "content": content, "metadata": metadata})
    return rows


def create_one_embedding(text: str, task_type: str) -> list[float]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{EMBED_MODEL}:embedContent"
    payload = {
        "model": f"models/{EMBED_MODEL}",
        "taskType": task_type,
        "outputDimensionality": EMBED_DIMENSIONS,
        "content": {"parts": [{"text": text}]},
    }
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": GEMINI_API_KEY,
    }
    response = httpx.post(url, json=payload, headers=headers, timeout=60)
    response.raise_for_status()
    data = response.json()
    values = (data.get("embedding") or {}).get("values")
    if not values:
        embeddings = data.get("embeddings") or []
        if embeddings:
            values = embeddings[0].get("values")
    if not values:
        raise RuntimeError(f"Gemini embedding 응답을 해석하지 못했습니다: {str(data)[:300]}")
    return values


def create_embeddings(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return [create_one_embedding(text, task_type) for text in texts]
        except Exception as exc:
            print(f"[Gemini 오류] {attempt}/{MAX_RETRIES}: {exc}")
            if attempt == MAX_RETRIES:
                raise
            time.sleep(2 * attempt)
    return []


def upload_rows(supabase, table: str, rows: list[dict]) -> None:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            supabase.table(table).upsert(rows).execute()
            return
        except Exception as exc:
            print(f"[Supabase 오류] {attempt}/{MAX_RETRIES}: {exc}")
            if attempt == MAX_RETRIES:
                raise
            time.sleep(2 * attempt)


def upload_dataset(supabase, dataset: dict) -> None:
    rows = load_rows(dataset["json_path"])
    total = len(rows)
    uploaded = 0
    print(f"\n[{dataset['label']}] {dataset['json_path'].name} -> {dataset['table']}")
    print(f"총 {total}개 청크 업로드")

    for batch_index, batch in enumerate(batch_list(rows, BATCH_SIZE), start=1):
        print(f"  배치 {batch_index}: embedding 생성 중 ({len(batch)}개)")
        embeddings = create_embeddings([row["content"] for row in batch])
        payload = []
        for row, embedding in zip(batch, embeddings):
            payload.append(
                {
                    "id": row["id"],
                    "content": row["content"],
                    "metadata": row["metadata"],
                    "embedding": embedding,
                }
            )
        upload_rows(supabase, dataset["table"], payload)
        uploaded += len(payload)
        print(f"  완료 {uploaded}/{total}")
        time.sleep(0.3)


def main() -> None:
    if "--dry-run" in sys.argv:
        for dataset in DATASETS:
            rows = load_rows(dataset["json_path"])
            print(f"{dataset['label']}: {len(rows)}개 -> {dataset['table']}")
        print("dry-run 완료: API 호출 없이 청크 파일만 확인했습니다.")
        return

    require_env()
    supabase = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)

    for dataset in DATASETS:
        upload_dataset(supabase, dataset)

    print("\n업로드 완료")


if __name__ == "__main__":
    main()
