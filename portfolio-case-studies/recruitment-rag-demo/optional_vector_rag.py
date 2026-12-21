"""Optional local vector retrieval and generation. Model downloads required.
Generated text is unverified; always check it against the returned excerpts.
"""
import argparse,json
from demo import DOCUMENTS

def run(query,generate=False):
    from langchain_community.vectorstores import FAISS
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_core.documents import Document
    embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    docs=[Document(page_content=d["text"],metadata={"source":d["id"]}) for d in DOCUMENTS]
    index=FAISS.from_documents(docs,embeddings)
    evidence=[{"source":d.metadata["source"],"excerpt":d.page_content} for d in index.similarity_search(query,k=3)]
    result={"query":query,"evidence":evidence,"generated":None}
    if generate:
        from transformers import pipeline
        generator=pipeline("text2text-generation",model="google/flan-t5-small",framework="pt",device=-1)
        context="\n".join(f"[{d['source']}] {d['excerpt']}" for d in evidence)
        prompt=f"Use only the fictional examples below. State matching evidence and source IDs; do not make hiring decisions.\n{context}\nQuery: {query}\nAnswer:"
        result["generated"]=generator(prompt,max_new_tokens=120,do_sample=False)[0]["generated_text"]
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("query");p.add_argument("--generate",action="store_true")
    args=p.parse_args();print(json.dumps(run(args.query,args.generate),indent=2))
