
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
from sentence_transformers import SentenceTransformer, util

# ---------------------------
# Load Career Prediction Model
# ---------------------------

model = joblib.load("career_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")
label_encoder = joblib.load("label_encoder.pkl")

app = FastAPI()

# Input models
class ResumeInput(BaseModel):
    text: str

class MentorInput(BaseModel):
    text: str

class SkillGapInput(BaseModel):
    career: str
    skills: list


@app.get("/")
def home():
    return {"message": "HerApt API is running!"}

# ---------------------------
# Career Prediction Endpoint
# ---------------------------

@app.post("/predict-career")
def predict_career(data: ResumeInput):

    features = vectorizer.transform([data.text])
    prediction = model.predict(features)[0]
    career = label_encoder.inverse_transform([prediction])[0]
    confidence = model.predict_proba(features).max()

    return {
        "predicted_career": career,
        "confidence": float(confidence)
    }

# ---------------------------
# Mentor Matching Setup
# ---------------------------

mentors = [
    {"name": "Aisha Sharma", "expertise": "Machine learning, python, data analytics, model building"},
    {"name": "Ritika Singh", "expertise": "UI UX design, user research, prototyping, figma"},
    {"name": "Neha Kapoor", "expertise": "Full stack development, react, node, databases"},
    {"name": "Sana Khan", "expertise": "Digital marketing, SEO, content strategy, branding"}
]

mentor_texts = [m["expertise"] for m in mentors]

# SBERT model loaded at startup so /docs does NOT freeze
mentor_model = None
mentor_embeddings = None

@app.on_event("startup")
def load_sbert_model():
    global mentor_model, mentor_embeddings
    print("🔥 Loading SBERT Mentor Matching Model...")
    mentor_model = SentenceTransformer("paraphrase-MiniLM-L6-v2")
    mentor_embeddings = mentor_model.encode(mentor_texts, convert_to_tensor=True)
    print("✅ SBERT Mentor Model Loaded!")

# ---------------------------
# Mentor Matching Endpoint
# ---------------------------

@app.post("/match-mentor")
def match_mentor_api(data: MentorInput):

    user_emb = mentor_model.encode(data.text, convert_to_tensor=True)
    similarities = util.pytorch_cos_sim(user_emb, mentor_embeddings)[0]

    best_idx = int(np.argmax(similarities))
    mentor = mentors[best_idx]

    return {
        "mentor_name": mentor["name"],
        "expertise": mentor["expertise"],
        "similarity_score": float(similarities[best_idx])
    }

# ---------------------------
# Skill Gap Analysis
# ---------------------------

required_skills = {
    "Data Science": ["python", "machine learning", "statistics", "data analysis", "pandas", "numpy"],
    "Web Development": ["html", "css", "javascript", "react", "nodejs"],
    "UI UX Design": ["figma", "wireframing", "user research", "prototyping"],
    "Full Stack Development": ["react", "nodejs", "mongodb", "express", "html", "css", "javascript"],
    "Digital Marketing": ["seo", "content strategy", "google analytics", "branding"]
}

def analyze_skill_gap(user_skills, career):
    user_skills = [s.lower() for s in user_skills]
    needed = required_skills.get(career, [])
    missing = [skill for skill in needed if skill not in user_skills]

    return {
        "target_career": career,
        "user_skills": user_skills,
        "required_skills": needed,
        "missing_skills": missing
    }

@app.post("/skill-gap")
def skill_gap_api(data: SkillGapInput):
    return analyze_skill_gap(data.skills, data.career)
