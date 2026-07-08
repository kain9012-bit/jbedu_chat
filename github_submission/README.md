# 전북특별자치도교육청 복무 문의 챗봇

전북특별자치도교육청 「학교행정업무 길라잡이」 제4편 복무 내용을 기반으로 만든 RAG 질의응답 챗봇입니다.
학교 현장의 휴가, 출장, 초과근무, 유연근무, 외부강의, 당직 관련 문의에 대해 길라잡이 근거와 함께 답변합니다.

## 구성

- `build_chunks_from_pdf.py`: PDF 앞 10쪽에서 두 가지 청크 파일 생성
- `chunks_semantic.json`: 시맨틱 문장 윈도우 청크
- `chunks_hierarchical.json`: 문서 경로를 포함한 계층형 청크
- `upload_bokmu_embeddings.py`: Gemini 임베딩 생성 후 Supabase 업로드
- `jeonbuk_bokmu_rag_dashboard/setup_supabase.sql`: Supabase 테이블, 인덱스, RPC 함수 생성
- `jeonbuk_bokmu_rag_dashboard/app.py`: 전북특별자치도교육청 복무 RAG API
- `jeonbuk_bokmu_rag_dashboard/static/index.html`: 학교행정업무 길라잡이 복무 RAG 화면
- `.env.example`: 실행에 필요한 환경 변수 예시

## 0. 환경 변수 설정

`.env.example`을 복사해 `.env`를 만들고 실제 API 키를 입력합니다.

```powershell
copy .env.example .env
```

주의: `.env`에는 실제 API 키가 들어가므로 GitHub에 올리지 않습니다.

## 1. 청크 생성

```powershell
cd C:\work\AIchampion\복무_RAG_과제
pip install pypdf
python build_chunks_from_pdf.py
```

생성 결과:

- `chunks_semantic.json`
- `chunks_hierarchical.json`

## 2. Supabase 준비

Supabase SQL Editor에서 아래 파일 전체를 실행합니다.

```text
jeonbuk_bokmu_rag_dashboard/setup_supabase.sql
```

생성되는 테이블:

- `bokmu_documents_semantic_20260708`
- `bokmu_documents_hierarchical_20260708`

생성되는 검색 함수:

- `match_bokmu_semantic_20260708`
- `match_bokmu_hierarchical_20260708`

## 3. Gemini API 키 설정

Google AI Studio에서 Gemini API 키를 발급한 뒤 `.env`에 넣습니다.

```env
GEMINI_API_KEY=발급받은_Gemini_API_키
GEMINI_EMBED_MODEL=gemini-embedding-001
EMBED_DIMENSIONS=1536
```

`EMBED_DIMENSIONS=1536`으로 맞춰 두었기 때문에 Supabase SQL의 `vector(1536)` 설정을 그대로 사용할 수 있습니다.

## 4. Supabase 업로드

`.env`에 Gemini와 Supabase 키가 들어있는지 확인한 뒤 실행합니다.

```powershell
cd C:\work\AIchampion\복무_RAG_과제
python upload_bokmu_embeddings.py
```

## 5. 대시보드 실행

```powershell
cd C:\work\AIchampion\복무_RAG_과제\jeonbuk_bokmu_rag_dashboard
pip install -r requirements.txt
uvicorn app:app --reload --host 127.0.0.1 --port 8000
```

브라우저에서 접속:

```text
http://127.0.0.1:8000
```

## 구현 방식

- Naive RAG: Supabase vector 검색 top-k 결과를 바로 답변 생성에 사용
- Advanced RAG: Supabase vector 검색 후보를 더 넓게 가져온 뒤 Cohere Rerank로 재정렬하고 답변 생성
- Chat Model: OpenRouter Chat Completions API
- Re-Rank: Cohere Rerank API
- Embedding: Gemini `gemini-embedding-001`, 1536 dimensions
