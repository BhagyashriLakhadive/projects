"""In-memory example API. Never deploy or upload real client data to this demo."""
from dataclasses import asdict
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field
from typing import Literal
from demo import DemoStore

app=FastAPI(title="Fictitious Document Workflow Demo")
store=DemoStore()

class Create(BaseModel):
    owner_id:str=Field(min_length=1,max_length=80)
    document_id:str=Field(min_length=1,max_length=80)
    document_type:Literal["identity_sample","business_sample","address_sample"]

class Change(BaseModel):
    actor:str
    role:Literal["client","reviewer"]
    new_status:Literal["draft","submitted","under_review","approved","rejected"]

@app.post("/documents")
def create(request:Create):
    try:return asdict(store.create(request.owner_id,request.document_id,request.document_type))
    except ValueError as e:raise HTTPException(status_code=400,detail=str(e))

@app.post("/documents/{document_id}/status")
def transition(document_id:str,request:Change):
    try:return asdict(store.transition(document_id,request.actor,request.role,request.new_status))
    except KeyError:raise HTTPException(status_code=404,detail="Document not found")
    except PermissionError as e:raise HTTPException(status_code=403,detail=str(e))
    except ValueError as e:raise HTTPException(status_code=400,detail=str(e))
