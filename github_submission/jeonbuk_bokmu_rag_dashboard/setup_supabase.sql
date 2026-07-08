-- Supabase SQL Editor에서 전체 실행
-- 과제용으로 테이블명과 함수명을 고유하게 구성했습니다.

create extension if not exists vector;

create table if not exists bokmu_documents_semantic_20260708 (
  id bigint primary key,
  content text not null,
  metadata jsonb default '{}'::jsonb,
  embedding vector(1536)
);

create table if not exists bokmu_documents_hierarchical_20260708 (
  id bigint primary key,
  content text not null,
  metadata jsonb default '{}'::jsonb,
  embedding vector(1536)
);

create index if not exists bokmu_semantic_embedding_idx_20260708
on bokmu_documents_semantic_20260708
using ivfflat (embedding vector_cosine_ops)
with (lists = 100);

create index if not exists bokmu_hierarchical_embedding_idx_20260708
on bokmu_documents_hierarchical_20260708
using ivfflat (embedding vector_cosine_ops)
with (lists = 100);

create or replace function match_bokmu_semantic_20260708(
  query_embedding vector(1536),
  match_count int default 5,
  filter jsonb default '{}'
)
returns table (
  id text,
  content text,
  metadata jsonb,
  similarity double precision
)
language sql
stable
as $$
  select
    d.id::text as id,
    d.content,
    d.metadata,
    1 - (d.embedding <=> query_embedding) as similarity
  from bokmu_documents_semantic_20260708 d
  where d.embedding is not null
    and d.metadata @> filter
  order by d.embedding <=> query_embedding
  limit match_count;
$$;

create or replace function match_bokmu_hierarchical_20260708(
  query_embedding vector(1536),
  match_count int default 5,
  filter jsonb default '{}'
)
returns table (
  id text,
  content text,
  metadata jsonb,
  similarity double precision
)
language sql
stable
as $$
  select
    d.id::text as id,
    d.content,
    d.metadata,
    1 - (d.embedding <=> query_embedding) as similarity
  from bokmu_documents_hierarchical_20260708 d
  where d.embedding is not null
    and d.metadata @> filter
  order by d.embedding <=> query_embedding
  limit match_count;
$$;
