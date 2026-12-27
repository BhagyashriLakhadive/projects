"""Small labeled retrieval evaluation; not validation of actual LLM output."""
import json
from pathlib import Path
from rag_service.documents import build_chunks
from rag_service.retrieval import LexicalIndex
from rag_service.service import make_answer

CASES=[
 ("When must invoices be prepared?","invoice_policy.txt"),
 ("Who approves an invoice before release?","invoice_policy.txt"),
 ("What are standard payment terms?","payment_policy.txt"),
 ("How should a partial receipt be linked?","payment_policy.txt"),
 ("Which documents are required for submission?","document_policy.txt"),
 ("Can draft documents be replaced?","document_policy.txt"),
 ("Which metric selects the forecasting model?","forecast_policy.txt"),
 ("When should analysts monitor errors?","forecast_policy.txt"),
 ("Where do API credentials belong?","security_policy.txt"),
 ("What type of records belong in public demonstrations?","security_policy.txt"),
 ("What is Jupiter's orbital period?",None),
 ("How do hummingbirds migrate?",None),
 ("What is the chemical formula for ozone?",None),
]

def evaluate():
    chunks=build_chunks(Path(__file__).parent/"data")
    index=LexicalIndex(chunks)
    positive, reciprocal, hits, negative, abstained = 0,0.,0,0,0
    details=[]
    for q,expected in CASES:
        response=make_answer(q,index,k=3)
        sources=[s["source"] for s in response["sources"]]
        if expected:
            positive+=1
            rank=next((i for i,s in enumerate(sources,1) if s==expected),None)
            hits+=int(rank is not None)
            reciprocal+=1/rank if rank else 0
            details.append({"question":q,"expected_source":expected,"rank":rank})
        else:
            negative+=1
            abstained+=int(response["mode"]=="abstained")
            details.append({"question":q,"expected_source":None,"abstained":response["mode"]=="abstained"})
    return {"dataset":"13 hand-labeled fictional queries; small illustrative benchmark",
            "answerable_queries":positive,"unanswerable_queries":negative,
            "hit_at_3":hits/positive,"mrr_at_3":reciprocal/positive,
            "unanswerable_abstention_rate":abstained/negative,"details":details}

if __name__=="__main__":
    print(json.dumps(evaluate(),indent=2))
