"""Local API for fictional metadata only. Static demo tokens are not production credentials."""
from fastapi import FastAPI,Header,HTTPException
from pydantic import BaseModel,Field
from workflow import Workflow
app=FastAPI(title="Client Onboarding Workflow")
store=Workflow()
class Create(BaseModel):
    case_id:str=Field(min_length=1,max_length=60)
class Document(BaseModel):
    kind:str
    sample_metadata:str=Field(min_length=7,max_length=1000)
class Change(BaseModel):
    status:str
def call(method,*args):
    try:return method(*args)
    except PermissionError as e:raise HTTPException(status_code=403,detail=str(e))
    except ValueError as e:raise HTTPException(status_code=409,detail=str(e))
    except KeyError:raise HTTPException(status_code=404,detail="Record not found")
@app.post("/cases")
def create(request:Create,x_demo_token:str=Header()):
    return call(store.create,request.case_id,x_demo_token)
@app.get("/cases/{case_id}")
def get(case_id:str,x_demo_token:str=Header()):
    return call(store.get,case_id,x_demo_token)
@app.put("/cases/{case_id}/documents")
def put(case_id:str,request:Document,x_demo_token:str=Header()):
    return call(store.put,case_id,x_demo_token,request.kind,request.sample_metadata)
@app.delete("/cases/{case_id}/documents/{kind}")
def remove(case_id:str,kind:str,x_demo_token:str=Header()):
    return call(store.remove,case_id,x_demo_token,kind)
@app.post("/cases/{case_id}/status")
def change(case_id:str,request:Change,x_demo_token:str=Header()):
    return call(store.transition,case_id,x_demo_token,request.status)
@app.get("/cases/{case_id}/audit")
def audit(case_id:str,x_demo_token:str=Header()):
    return call(store.history,case_id,x_demo_token)
