"""Evidence-first retrieval over fictional profiles; no candidate ranking or hiring decisions."""
from dataclasses import dataclass,asdict
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PROFILES = {
 "P001": """[Skills] Python, SQL, pandas, statistical analysis, forecasting.
[Project] Built demand prediction using lag features, expanding-window validation, ARIMA and RMSE.
[Experience] Cleaned transaction data and prepared weekly inventory reports.""",
 "P002": """[Skills] Python, text preprocessing, embeddings, vector search, FastAPI.
[Project] Implemented document chunking and retrieval-augmented generation; tested retrieval recall.
[Experience] Designed an API for source-grounded document lookup.""",
 "P003": """[Skills] SQL, Power BI, DAX, Excel, data visualization.
[Project] Developed a retail revenue dashboard and analyzed discount, cost and margin.
[Experience] Prepared monthly KPI summaries and financial reports.""",
 "P004": """[Skills] Python, scikit-learn, logistic regression, random forest.
[Project] Classified transaction risk; measured precision, recall and ROC AUC.
[Experience] Implemented feature transformations and chronological evaluation."""
}
@dataclass(frozen=True)
class Chunk:
    source:str
    profile_id:str
    section:str
    text:str


def parse_profiles(profiles):
    chunks=[]
    for identifier,text in profiles.items():
        for line in text.strip().splitlines():
            match=re.fullmatch(r"\[([^\]]+)\]\s+(.+)",line.strip())
            if not match: raise ValueError(f"Invalid section in {identifier}")
            section,body=match.groups()
            chunks.append(Chunk(f"{identifier}:{section.lower()}",identifier,section,body))
    return chunks


class EvidenceIndex:
    def __init__(self,profiles=PROFILES):
        self.chunks=parse_profiles(profiles)
        self.vectorizer=TfidfVectorizer(ngram_range=(1,2),stop_words="english",sublinear_tf=True)
        self.matrix=self.vectorizer.fit_transform([c.text for c in self.chunks])
    def retrieve(self,query,k=4,profile_id=None):
        if not isinstance(query,str) or not query.strip() or not 1<=k<=12:
            raise ValueError("Nonempty query and k between 1 and 12 required")
        if profile_id and profile_id not in {c.profile_id for c in self.chunks}: raise KeyError(profile_id)
        sims=cosine_similarity(self.vectorizer.transform([query]),self.matrix).ravel()
        ids=sorted(range(len(sims)),key=lambda i:(-sims[i],self.chunks[i].source))
        return [{**asdict(self.chunks[i]),"similarity":round(float(sims[i]),5)} for i in ids
                if sims[i]>0 and (not profile_id or self.chunks[i].profile_id==profile_id)][:k]
    def answer(self,query,k=4,profile_id=None):
        evidence=self.retrieve(query,k,profile_id)
        statements=[{"claim":e["text"],"source":e["source"]} for e in evidence]
        return {"query":query,"profile_scope":profile_id,"evidence":evidence,
                "grounded_summary":statements,"status":"evidence_found" if evidence else "insufficient_evidence"}


INDEX=EvidenceIndex()
def answer(query,k=4,profile_id=None):
    return INDEX.answer(query,k,profile_id)
