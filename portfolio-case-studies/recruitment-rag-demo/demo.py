"""Offline evidence retrieval demonstration with fictional profiles.
Similarity is not an applicant quality score or a hiring recommendation.
"""
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DOCUMENTS=[
    {"id":"sample-A:skills","text":"Fictional profile A: Python, SQL, Pandas, data cleaning and statistical analysis."},
    {"id":"sample-A:project","text":"Fictional profile A: trained regression models and evaluated time series using RMSE."},
    {"id":"sample-B:skills","text":"Fictional profile B: text processing, semantic search, embeddings and document retrieval."},
    {"id":"sample-B:project","text":"Fictional profile B: developed a RAG prototype with a vector index and FastAPI."},
    {"id":"sample-C:skills","text":"Fictional profile C: Power BI, dashboard design, SQL and visualization."},
    {"id":"sample-C:project","text":"Fictional profile C: built sample sales dashboards and menu analytics."},
]

def retrieve(query,k=3):
    if not query.strip():
        raise ValueError("Query must not be blank.")
    if not 1<=k<=len(DOCUMENTS):
        raise ValueError("k outside valid range.")
    vectorizer=TfidfVectorizer(ngram_range=(1,2),stop_words="english")
    index=vectorizer.fit_transform([d["text"] for d in DOCUMENTS])
    scores=cosine_similarity(vectorizer.transform([query]),index).ravel()
    ordered=sorted(range(len(scores)),key=lambda i:(-scores[i],i))
    return [{"source":DOCUMENTS[i]["id"],"excerpt":DOCUMENTS[i]["text"],
             "retrieval_similarity":round(float(scores[i]),3)}
            for i in ordered[:k] if scores[i]>0]

def answer(query,k=3):
    evidence=retrieve(query,k)
    return {"query":query,"evidence":evidence,
            "summary":"Retrieved matching fictional profile excerpts for manual review." if evidence
                       else "No matching evidence found.",
            "limitation":"Offline evidence retrieval only; not an LLM or a hiring decision."}

if __name__=="__main__":
    print(json.dumps(answer("Python SQL time series forecasting RMSE"),indent=2))
