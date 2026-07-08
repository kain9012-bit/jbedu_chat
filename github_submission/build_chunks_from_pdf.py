import json
import re
import sys
from pathlib import Path

DEPS = Path(__file__).resolve().parent / ".deps"
if DEPS.exists():
    sys.path.insert(0, str(DEPS))

from pypdf import PdfReader


ROOT = Path(__file__).resolve().parent
PDF_PATH = ROOT.parent / "제4편복무.pdf"
DOCUMENT_TITLE = "전북특별자치도교육청 학교행정업무 길라잡이 제4편 복무"
MAX_PAGES = 10
SEMANTIC_OUT = ROOT / "chunks_semantic.json"
HIERARCHICAL_OUT = ROOT / "chunks_hierarchical.json"


def clean_text(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    marker = "\u241e"
    marked = re.sub(r"([.!?。])\s+", rf"\1{marker}", text)
    marked = re.sub(r"((?:다|요|함|음)\.)\s+", rf"\1{marker}", marked)
    return [part.strip() for part in marked.split(marker) if part.strip()]


def chunk_by_size(text: str, max_chars: int = 950, overlap_chars: int = 160) -> list[str]:
    sentences = split_sentences(text)
    if not sentences:
        return []

    chunks = []
    current = ""
    for sentence in sentences:
        candidate = f"{current} {sentence}".strip()
        if len(candidate) <= max_chars:
            current = candidate
            continue

        if current:
            chunks.append(current)
            current = current[-overlap_chars:].strip()
        current = f"{current} {sentence}".strip()

    if current:
        chunks.append(current)
    return chunks


def infer_topic(text: str, fallback: str) -> str:
    topic_patterns = [
        r"(휴가)",
        r"(출장)",
        r"(초과근무)",
        r"(유연근무제)",
        r"(외부강의\s*등)",
        r"(당직\s*및\s*비상근무)",
        r"(자주\s*쓰는\s*휴가)",
    ]
    for pattern in topic_patterns:
        match = re.search(pattern, text)
        if match:
            return re.sub(r"\s+", " ", match.group(1)).strip()
    return fallback


def read_pages() -> list[dict]:
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF 파일을 찾을 수 없습니다: {PDF_PATH}")

    reader = PdfReader(str(PDF_PATH))
    pages = []
    for page_index, page in enumerate(reader.pages[:MAX_PAGES], start=1):
        text = clean_text(page.extract_text() or "")
        if not text:
            continue
        pages.append(
            {
                "page": page_index,
                "content": text,
                "topic": infer_topic(text, f"복무 {page_index}쪽"),
            }
        )
    return pages


def build_semantic_chunks(pages: list[dict]) -> list[dict]:
    chunks = []
    chunk_id = 1
    for page in pages:
        for local_index, body in enumerate(chunk_by_size(page["content"]), start=1):
            topic = infer_topic(body, page["topic"])
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "content": body,
                    "metadata": {
                        "source": "제4편복무.pdf",
                        "chunking": "semantic_sentence_window",
                        "document_title": DOCUMENT_TITLE,
                        "section": topic,
                        "page_start": page["page"],
                        "page_end": page["page"],
                        "local_chunk": local_index,
                        "source_path": f"학교행정업무 길라잡이 > 제4편 복무 > {topic} > PDF {page['page']}쪽",
                    },
                }
            )
            chunk_id += 1
    return chunks


def build_hierarchical_chunks(pages: list[dict]) -> list[dict]:
    chunks = []
    chunk_id = 1
    for page in pages:
        topic = page["topic"]
        for local_index, body in enumerate(chunk_by_size(page["content"], max_chars=1250, overlap_chars=220), start=1):
            path = f"학교행정업무 길라잡이 > 제4편 복무 > {topic} > PDF {page['page']}쪽 > 단락 {local_index}"
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "document_title": DOCUMENT_TITLE,
                    "chapter": "제4편",
                    "section": topic,
                    "article_no": f"PDF-{page['page']}",
                    "article_title": topic,
                    "source_path": path,
                    "content": f"{path}\n\n{body}",
                    "metadata": {
                        "source": "제4편복무.pdf",
                        "chunking": "hierarchical_path_window",
                        "page_start": page["page"],
                        "page_end": page["page"],
                        "local_chunk": local_index,
                        "source_path": path,
                    },
                }
            )
            chunk_id += 1
    return chunks


def write_json(path: Path, data: list[dict]) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    pages = read_pages()
    semantic = build_semantic_chunks(pages)
    hierarchical = build_hierarchical_chunks(pages)

    if len(sys.argv) == 3 and sys.argv[1] == "--stdout":
        selected = {"semantic": semantic, "hierarchical": hierarchical}[sys.argv[2]]
        print(json.dumps(selected, ensure_ascii=False, indent=2))
        return

    write_json(SEMANTIC_OUT, semantic)
    write_json(HIERARCHICAL_OUT, hierarchical)

    print(f"PDF: {PDF_PATH}")
    print(f"사용 페이지: {len(pages)}쪽 / 최대 {MAX_PAGES}쪽")
    print(f"시맨틱 청크: {len(semantic)}개 -> {SEMANTIC_OUT.name}")
    print(f"계층형 청크: {len(hierarchical)}개 -> {HIERARCHICAL_OUT.name}")


if __name__ == "__main__":
    main()
