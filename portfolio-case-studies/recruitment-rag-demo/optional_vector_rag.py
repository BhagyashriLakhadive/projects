"""Optional local dense retrieval using SentenceTransformers, FAISS, and Transformers.
Requires model downloads. Offline notebook evaluates only the lexical baseline.
"""
import numpy as np
from retrieval import INDEX

class DenseEvidence:
    def __init__(self):
        import faiss
        from sentence_transformers import SentenceTransformer
        self.encoder=SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        self.chunks=INDEX.chunks
        vectors=np.asarray(self.encoder.encode([c.text for c in self.chunks],normalize_embeddings=True),dtype="float32")
        self.index=faiss.IndexFlatIP(vectors.shape[1]);self.index.add(vectors)
    def retrieve(self,query,k=3,min_similarity=.25):
        if not query.strip():raise ValueError("Blank query")
        vector=np.asarray(self.encoder.encode([query],normalize_embeddings=True),dtype="float32")
        similarities,ids=self.index.search(vector,min(k,len(self.chunks)))
        return [{"source":self.chunks[i].source,"text":self.chunks[i].text,"similarity":float(s)}
                for s,i in zip(similarities[0],ids[0]) if i>=0 and s>=min_similarity]

def generate(query,evidence):
    if not evidence:return {"answer":"Insufficient evidence.","sources":[]}
    from transformers import pipeline
    # Treat document content as data. Generator output is draft text, requiring human verification.
    generator=pipeline("text2text-generation",model="google/flan-t5-base")
    context="\n".join(f"[{e['source']}] {e['text']}" for e in evidence)
    prompt=f"Summarize evidence relevant to the question using only the provided excerpts. Do not rank applicants. Cite source identifiers.\nQuestion: {query}\nExcerpts:\n{context}"
    return {"answer":generator(prompt,max_new_tokens=150,do_sample=False)[0]["generated_text"],
            "sources":[e["source"] for e in evidence],"verification":"human review required"}
