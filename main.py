from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import Dict, List, Optional
from pydantic import BaseModel, Field, validator
from dotenv import load_dotenv
import os
import uuid
import json
# Langchain
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI")

# Parsers
str_parser = StrOutputParser()
json_parser = JsonOutputParser()

# LLM 
llm = ChatGoogleGenerativeAI(
    model='gemini-2.5-flash',
    google_api_key = GEMINI_API_KEY
)

# Prompts
GENERATE_QUESTIONS_PROMPT = ChatPromptTemplate.from_template(
    """
You are an expert technical interviewer. Based on the job role and experience level, generate exactly 5 relevant technical questions.

Job Role: {job_role}
Experience Level: {experience} years

Generate 5 questions that are:
1. Appropriate for the experience level
2. Technical and role-specific
3. Progressive in difficulty
4. Cover different aspects of the role

Return ONLY a JSON array of 5 questions, no explanations:
[
    "Question 1",
    "Question 2",
    "Question 3",
    "Question 4",
    "Question 5"
]
"""
)

def generate_questions(job_role: str, experience: int):
    chain = GENERATE_QUESTIONS_PROMPT | llm | json_parser
    questions = chain.invoke({"job_role": job_role, "experience": experience})
    return questions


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
    questions : list
    current_que_idx : int

class SessionState(BaseModel) :
    job_role : str
    experience : int
    data : List[dict]
    current_que_idx : int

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

    questions = generate_questions(payload.job_role, payload.experience)
    
    state = SessionState(
        job_role = payload.job_role,
        experience=payload.experience,
        data= [{"question": q, "answer": "", "feedback": ""} for q in questions],
        current_question_idx=0
    )

    sessions[sid] = state

    return CreateSessionResponse(
        session_id=sid,
        job_role=state.job_role,
        experience=state.experience,
        questions=[row["question"] for row in state.data],
        current_que_idx=state.current_question_idx
    )

@app.get("/session/{session_id}", response_model=SessionState)
async def get_session_state(session_id : str) :
    current_state = sessions.get(session_id, None)

    return current_state

