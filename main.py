from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import Dict
from pydantic import BaseModel, Field, validator
from dotenv import load_dotenv
import os
import uuid

load_dotenv()


# APP and CORS
app = FastAPI(
    debug=True,
    title="AI Interviewer API",
    version="1.0.0"
)

# BaseModels 

class CreateSessionRequest(BaseModel) :
    job_role : str = Field(..., example="React Developer")
    experience : int = Field(..., ge=0, le=50)

class CreateSessionResponse(BaseModel) :
    session_id : str
    job_role : str
    experience : int

class SessionState(BaseModel) :
    job_role : str
    experience : int

# In-Memory Store ]
sessions: Dict[str, SessionState] = {}


@app.get("/")
def root() :
    return {
        'message' : "Root"
    }

@app.get("/health")
async def health() :
    return {
        'status' : 'Health OK'
    }

@app.post("/session", response_model=CreateSessionResponse, status_code=201)
async def create_session(payload : CreateSessionRequest) :
    """Create a new interview session and return only the session ID"""
    
    sid = uuid.uuid4().hex
    
    state = SessionState(
        job_role = payload.job_role,
        experience=payload.experience
    )

    sessions[sid] = state

    return CreateSessionResponse(
        session_id=sid,
        job_role=state.job_role,
        experience=state.experience
    )
