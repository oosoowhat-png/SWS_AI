from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from rag import ask_question


app = FastAPI()


# ALLOW FRONTEND CONNECTION
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# REQUEST FORMAT
class ChatRequest(BaseModel):
    question: str


# API ENDPOINT
@app.post("/api/chat")
def chat(request: ChatRequest):

    result = ask_question(request.question)

    return {
        "answer": result["answer"],
        "sources": result["sources"]
    }