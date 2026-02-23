import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from peft import PeftModel
import os

from sqlalchemy import create_engine, Column, Integer, String, DateTime, ForeignKey, Text
from sqlalchemy.orm import declarative_base, sessionmaker, relationship
from datetime import datetime
import bcrypt
from fastapi import UploadFile, File, Form, Depends, HTTPException

from recommendation_rag import recommender

# ======================================================
# CONFIG
# ======================================================

BASE_MODEL = "unsloth/mistral-7b-instruct-v0.2-bnb-4bit"

LORA_PATH = r"C:\Users\user\Desktop\mental_health_chatbot\mistral-student-lora\mistral-student-lora-unsloth"

DEVICE = 0 if torch.cuda.is_available() else -1
TORCH_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"\nRunning on: {TORCH_DEVICE}")

# ======================================================
# LOAD CHAT MODEL
# ======================================================

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    device_map="auto"
)

model = PeftModel.from_pretrained(model, LORA_PATH)
model.eval()

print("Chat model loaded")

# ======================================================
# LOAD EMOTION CLASSIFIER
# ======================================================

emotion_classifier = pipeline(
    "text-classification",
    model="SamLowe/roberta-base-go_emotions",
    return_all_scores=True,
    device=DEVICE
)

print("Emotion classifier loaded")

# ======================================================
# FASTAPI
# ======================================================

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ======================================================
# DATABASE SETUP (SQLite)
# ======================================================

SQLALCHEMY_DATABASE_URL = "sqlite:///./mindbloom.db"
engine = create_engine(SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True)
    password_hash = Column(String)
    sessions = relationship("ChatSession", back_populates="user", cascade="all, delete")

class ChatSession(Base):
    __tablename__ = "chat_sessions"
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, ForeignKey("users.username"), index=True)
    title = Column(String, default="New Chat")
    created_at = Column(DateTime, default=datetime.utcnow)
    user = relationship("User", back_populates="sessions")
    messages = relationship("ChatMessage", back_populates="session", cascade="all, delete")

class ChatMessage(Base):
    __tablename__ = "chat_messages"
    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(Integer, ForeignKey("chat_sessions.id"), index=True)
    role = Column(String)  # "user" or "bot"
    content = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)
    session = relationship("ChatSession", back_populates="messages")

class ResponseFeedback(Base):
    """
    Stores DPO preference data.
    feedback = 1  → thumbs up  (chosen)
    feedback = -1 → thumbs down (rejected)
    """
    __tablename__ = "response_feedback"
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, index=True)
    prompt = Column(Text)          # the user message that triggered the response
    response = Column(Text)        # the bot response being rated
    feedback = Column(Integer)     # 1 or -1
    created_at = Column(DateTime, default=datetime.utcnow)

Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

class ChatRequest(BaseModel):
    message: str
    session_id: int | None = None
    username: str | None = None

class AuthRequest(BaseModel):
    username: str
    password: str

class RecommendRequest(BaseModel):
    category: str
    emotion_context: str

class NewSessionRequest(BaseModel):
    username: str
    title: str = "New Chat"

class FeedbackRequest(BaseModel):
    username: str | None = None
    prompt: str              # the user message
    response: str            # the bot response
    feedback: int            # 1 = thumbs up, -1 = thumbs down

BASE_SYSTEM_PROMPT = (
    "You are a calm, empathetic mental health assistant for university students. "
    "Respond kindly and supportively."
)

# ======================================================
# DPO PREFERENCE CACHE (in-memory, refreshed per request)
# ======================================================

MAX_FEW_SHOT = 3  # max positive examples to inject

def build_dpo_system_prompt(db, username: str | None) -> str:
    """
    Augments the system prompt with recent thumbs-up (chosen) examples
    so the model steers toward response styles the user has liked.
    This is the inference-time manifestation of DPO preference learning.
    """
    query = (
        db.query(ResponseFeedback)
        .filter(ResponseFeedback.feedback == 1)
        .order_by(ResponseFeedback.created_at.desc())
    )
    if username:
        # User-specific positives first, then fall back to global
        user_positives = query.filter(ResponseFeedback.username == username).limit(MAX_FEW_SHOT).all()
        if len(user_positives) < MAX_FEW_SHOT:
            global_positives = (
                db.query(ResponseFeedback)
                .filter(ResponseFeedback.feedback == 1)
                .filter(ResponseFeedback.username != username)
                .order_by(ResponseFeedback.created_at.desc())
                .limit(MAX_FEW_SHOT - len(user_positives))
                .all()
            )
            positives = user_positives + global_positives
        else:
            positives = user_positives
    else:
        positives = query.limit(MAX_FEW_SHOT).all()

    if not positives:
        return BASE_SYSTEM_PROMPT

    examples = "\n".join(
        f"  User: {p.prompt}\n  Assistant: {p.response}"
        for p in positives
    )
    return (
        BASE_SYSTEM_PROMPT +
        "\n\nHere are examples of responses the user found especially helpful "
        "(prefer this style and tone):\n" + examples
    )

# ======================================================
# EMOTION SCORING FUNCTION
# ======================================================

def analyze_emotion_real(text):
    results = emotion_classifier(text)[0]

    emotion_scores = {item["label"]: item["score"] for item in results}

    # Summing up top negative/stress-related emotions from SamLowe/roberta-base-go_emotions
    stress_labels = ["anger", "annoyance", "disapproval", "disgust", "fear", "grief", "nervousness", "sadness"]
    
    stress_score = sum(emotion_scores.get(label, 0) for label in stress_labels) * 100

    is_stress = stress_score > 10.0 # Threshold to determine if it's worth showing

    return round(stress_score, 2), is_stress

# ======================================================
# CHAT ENDPOINT
# ======================================================

# ======================================================
# ENDPOINTS
# ======================================================

@app.post("/signup")
def signup(req: AuthRequest, db = Depends(get_db)):
    db_user = db.query(User).filter(User.username == req.username).first()
    if db_user:
        raise HTTPException(status_code=400, detail="Username is already taken.")
    
    hashed_password = bcrypt.hashpw(req.password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
    new_user = User(username=req.username, password_hash=hashed_password)
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    return {"message": "User created successfully"}

@app.post("/login")
def login(req: AuthRequest, db = Depends(get_db)):
    db_user = db.query(User).filter(User.username == req.username).first()
    if not db_user or not bcrypt.checkpw(req.password.encode("utf-8"), db_user.password_hash.encode("utf-8")):
        raise HTTPException(status_code=400, detail="Invalid username or password")
    
    return {"message": "Login successful", "username": db_user.username}

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    # Simply accept the file for the UI representation, real parsing would happen here
    file_location = f"uploaded_{file.filename}"
    return {"info": f"file '{file.filename}' saved contextually."}

@app.post("/recommend")
def get_recommendation(req: RecommendRequest):
    results = recommender.recommend(req.category, req.emotion_context)
    if not results:
        return {"response": f"I couldn't find any specific {req.category} for your current feelings, but remember I'm here to talk."}
    
    # Format the RAG response
    suggestions = "\n".join([f"- **{item['title']}**: {item['description']}" for item in results])
    response_text = f"Based on how you're feeling, here are some {req.category} that might help:\n{suggestions}"
    return {"response": response_text}

@app.post("/sessions")
def create_session(req: NewSessionRequest, db = Depends(get_db)):
    session = ChatSession(username=req.username, title=req.title)
    db.add(session)
    db.commit()
    db.refresh(session)
    return {"session_id": session.id, "title": session.title, "created_at": session.created_at}

@app.get("/sessions")
def list_sessions(username: str, db = Depends(get_db)):
    sessions = (
        db.query(ChatSession)
        .filter(ChatSession.username == username)
        .order_by(ChatSession.created_at.desc())
        .all()
    )
    return [
        {"session_id": s.id, "title": s.title, "created_at": s.created_at.isoformat()}
        for s in sessions
    ]

@app.get("/sessions/{session_id}/messages")
def get_session_messages(session_id: int, db = Depends(get_db)):
    msgs = (
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at.asc())
        .all()
    )
    return [
        {"role": m.role, "content": m.content, "created_at": m.created_at.isoformat()}
        for m in msgs
    ]

def _save_message(db, session_id: int, role: str, content: str) -> int:
    msg = ChatMessage(session_id=session_id, role=role, content=content)
    db.add(msg)
    db.commit()
    db.refresh(msg)
    return msg.id

@app.post("/feedback")
def submit_feedback(req: FeedbackRequest, db = Depends(get_db)):
    """Store a thumbs-up / thumbs-down preference signal (DPO data)."""
    if req.feedback not in (1, -1):
        raise HTTPException(status_code=400, detail="feedback must be 1 or -1")
    entry = ResponseFeedback(
        username=req.username,
        prompt=req.prompt,
        response=req.response,
        feedback=req.feedback,
    )
    db.add(entry)
    db.commit()
    # Count totals for this user to return
    up   = db.query(ResponseFeedback).filter(ResponseFeedback.username == req.username, ResponseFeedback.feedback ==  1).count()
    down = db.query(ResponseFeedback).filter(ResponseFeedback.username == req.username, ResponseFeedback.feedback == -1).count()
    return {"message": "Feedback recorded", "thumbs_up": up, "thumbs_down": down}

@app.post("/chat")
async def chat(request: ChatRequest, db = Depends(get_db)):

    user_input = request.message

    # Real emotional analysis
    stress_score, is_stress = analyze_emotion_real(user_input)

    # ── DPO-guided system prompt ──────────────────────────────────────────
    # Inject thumbs-up examples so the model steers toward preferred styles.
    dpo_system_prompt = build_dpo_system_prompt(db, request.username)

    chat_messages = [
        {"role": "system", "content": dpo_system_prompt},
        {"role": "user", "content": user_input},
    ]

    input_ids = tokenizer.apply_chat_template(
        chat_messages,
        return_tensors="pt"
    ).to(TORCH_DEVICE)

    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_new_tokens=180,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.15,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    if "[/INST]" in response:
        response = response.split("[/INST]")[-1].strip()

    if "###" in response:
        response = response.split("###")[0].strip()

    # ── Persist to session ────────────────────────────────────────────────
    bot_msg_id = None
    if request.session_id:
        session_obj = db.query(ChatSession).filter(ChatSession.id == request.session_id).first()
        if session_obj and session_obj.title == "New Chat":
            session_obj.title = user_input[:60]
            db.commit()
        _save_message(db, request.session_id, "user", user_input)
        bot_msg_id = _save_message(db, request.session_id, "bot", response)

    return {
        "response": response,
        "stress_score": stress_score,
        "is_stress": is_stress,
        "bot_msg_id": bot_msg_id,   # frontend uses this when submitting feedback
        "prompt": user_input,       # echoed back so frontend can build feedback payload
    }

if __name__ == "__main__":
    import uvicorn
    print("\nStarting MindBloom Server...")
    uvicorn.run(app, host="127.0.0.1", port=8000)
