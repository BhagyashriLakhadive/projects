"""Read-only, local document QA service; no document uploads or automated decisions."""
import os
from pathlib import Path
from functools import lru_cache
import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from .documents import build_chunks
from .retrieval import LexicalIndex, DenseIndex, Ollama
from .service import make_answer

class AskRequest(BaseModel):
    question: str = Field(min_length=3,max_length=1000)
    k: int = Field(default=3,ge=1,le=8)

def create_app(folder=None, backend=None):
    app=FastAPI(title="Evidence-grounded Document QA",version="1.0")
    data=Path(folder or os.getenv("RAG_DATA_DIR",str(Path(__file__).resolve().parent.parent/"data")))
    mode=backend or os.getenv("RAG_BACKEND","lexical")
    if mode not in {"lexical","ollama"}:
        raise ValueError("RAG_BACKEND must be lexical or ollama")

    @lru_cache(maxsize=1)
    def engine():
        chunks=build_chunks(data)
        if mode=="lexical":
            return LexicalIndex(chunks),None,0.05
        client=Ollama(embedding_model=os.getenv("OLLAMA_EMBED_MODEL","nomic-embed-text"),
                      chat_model=os.getenv("OLLAMA_CHAT_MODEL","qwen2.5:1.5b"))
        return DenseIndex(chunks,client),client,0.35

    @app.get("/health")
    def health():
        return {"status":"configured","backend":mode}

    @app.post("/ask")
    def ask(request:AskRequest):
        if not request.question.strip():
            raise HTTPException(422,"Question is empty")
        try:
            index,generator,threshold=engine()
            return make_answer(request.question,index,generator,k=request.k,threshold=threshold)
        except (httpx.HTTPError,ImportError) as e:
            raise HTTPException(503,"Local model or optional dependencies unavailable") from e
        except ValueError as e:
            raise HTTPException(422,str(e)) from e
    return app

app=create_app()
