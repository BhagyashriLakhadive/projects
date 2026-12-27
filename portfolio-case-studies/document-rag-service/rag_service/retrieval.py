"""Offline lexical and optional local Ollama + Qdrant dense retrieval."""
from dataclasses import dataclass
import math
import numpy as np
import httpx
from sklearn.feature_extraction.text import TfidfVectorizer
from urllib.parse import urlsplit
from .documents import Chunk

@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float

class LexicalIndex:
    def __init__(self, chunks):
        self.chunks=list(chunks)
        self.vectorizer=TfidfVectorizer(stop_words="english", ngram_range=(1,2), sublinear_tf=True)
        self.matrix=self.vectorizer.fit_transform([c.text for c in self.chunks])

    def search(self, query, k=3, threshold=0.05):
        q=self.vectorizer.transform([query])
        scores=(self.matrix @ q.T).toarray().ravel()
        ranked=sorted(range(len(scores)),key=lambda i:(-scores[i],self.chunks[i].id))
        return [Hit(self.chunks[i],float(scores[i])) for i in ranked[:k]
                if scores[i] > 0 and scores[i] >= threshold]

class Ollama:
    """Use only loopback model server; no documents are sent to a paid API."""
    def __init__(self, base_url="http://127.0.0.1:11434", embedding_model="nomic-embed-text",
                 chat_model="qwen2.5:1.5b"):
        url=urlsplit(base_url)
        if url.scheme!="http" or url.hostname not in {"127.0.0.1","localhost","::1"} or url.username:
            raise ValueError("Only a local loopback Ollama server is supported")
        self.base_url=base_url.rstrip("/")
        self.embedding_model=embedding_model
        self.chat_model=chat_model

    def embed(self, texts):
        response=httpx.post(self.base_url+"/api/embed",
            json={"model":self.embedding_model,"input":list(texts)},timeout=90)
        response.raise_for_status()
        return response.json()["embeddings"]

    def generate(self, messages):
        response=httpx.post(self.base_url+"/api/chat",json={"model":self.chat_model,
            "messages":messages,"stream":False,"options":{"temperature":0}},timeout=120)
        response.raise_for_status()
        return response.json()["message"]["content"]

class DenseIndex:
    """Qdrant local mode: no hosted service or external vector database account."""
    def __init__(self, chunks, embedder):
        from qdrant_client import QdrantClient, models
        self.client=QdrantClient(location=":memory:")
        self.collection="reference_documents"
        self.chunks=list(chunks)
        self.embedder=embedder
        self.models=models
        vectors=np.asarray(embedder.embed([c.text for c in self.chunks]),float)
        if vectors.ndim!=2 or len(vectors)!=len(self.chunks) or not np.isfinite(vectors).all():
            raise ValueError("Invalid document embeddings")
        self.dimension=vectors.shape[1]
        self.client.create_collection(collection_name=self.collection,
            vectors_config=models.VectorParams(size=self.dimension,distance=models.Distance.COSINE))
        self.client.upsert(collection_name=self.collection,points=[
            models.PointStruct(id=i,vector=v.tolist(),payload={"chunk_id":c.id})
            for i,(c,v) in enumerate(zip(self.chunks,vectors))])

    def search(self,query,k=3,threshold=0.35):
        vector=np.asarray(self.embedder.embed([query]),float)
        if vector.shape!=(1,self.dimension) or not np.isfinite(vector).all():
            raise ValueError("Invalid query embedding")
        response=self.client.query_points(collection_name=self.collection,
            query=vector[0].tolist(),limit=k,score_threshold=threshold)
        return [Hit(self.chunks[int(p.id)],float(p.score)) for p in response.points
                if math.isfinite(p.score)]
