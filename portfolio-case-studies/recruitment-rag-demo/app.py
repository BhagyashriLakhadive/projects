from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field
from demo import answer

app=FastAPI(title="Fictional Profile Evidence Retrieval Demo")

class Query(BaseModel):
    query:str=Field(min_length=1,max_length=500)
    k:int=Field(default=3,ge=1,le=6)

@app.post("/retrieve")
def find_evidence(request:Query):
    if not request.query.strip():
        raise HTTPException(status_code=422,detail="Query must not be blank.")
    return answer(request.query,request.k)
