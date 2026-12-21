from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field
from retrieval import answer

app=FastAPI(title="Profile Evidence Retrieval")
class Query(BaseModel):
    query:str=Field(min_length=1,max_length=500)
    k:int=Field(default=4,ge=1,le=12)
    profile_id:str|None=None

@app.post("/retrieve")
def find_evidence(request:Query):
    try:return answer(request.query,request.k,request.profile_id)
    except ValueError as e:raise HTTPException(status_code=422,detail=str(e))
    except KeyError:raise HTTPException(status_code=404,detail="Unknown fictional profile")
