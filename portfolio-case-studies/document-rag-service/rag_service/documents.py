"""Parse local documents, preserving source and page provenance."""
from dataclasses import dataclass
from pathlib import Path
import re
from pypdf import PdfReader

@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    page: int
    text: str

def read_document(path):
    path = Path(path)
    if path.stat().st_size > 5_000_000:
        raise ValueError(f"Document too large: {path.name}")
    if path.suffix.lower() == ".txt":
        return [(1, path.read_text(encoding="utf-8"))]
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(path)
        if reader.is_encrypted or len(reader.pages) > 100:
            raise ValueError(f"Encrypted or oversized PDF: {path.name}")
        pages = [(i+1, page.extract_text() or "") for i,page in enumerate(reader.pages)]
        if not any(text.strip() for _,text in pages):
            raise ValueError(f"No extractable text in {path.name}; OCR is outside this demo")
        return pages
    raise ValueError(f"Unsupported source type: {path.suffix}")

def build_chunks(folder, words=100, overlap=20):
    if not 0 <= overlap < words or words < 10:
        raise ValueError("Require 0 <= overlap < chunk size and at least 10 words")
    folder = Path(folder)
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in {".txt",".pdf"})
    if not files or len(files)>50:
        raise ValueError("Use 1–50 local PDF or text documents")
    result = []
    for doc_num, path in enumerate(files,1):
        for page, raw in read_document(path):
            tokens = re.sub(r"\s+", " ", raw).strip().split()
            for i,start in enumerate(range(0,len(tokens),words-overlap),1):
                body = " ".join(tokens[start:start+words])
                if body:
                    result.append(Chunk(f"D{doc_num}-P{page}-C{i}", path.name, page, body))
                if start+words >= len(tokens):
                    break
    if not result:
        raise ValueError("No extractable chunks")
    return result
