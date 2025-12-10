

from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
from sentence_transformers import SentenceTransformer, util
from typing import List, Optional
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# ============================
# Load ML Models
# ============================

model = joblib.load("career_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")
label_encoder = joblib.load("label_encoder.pkl")

app = FastAPI()


# ============================
# INPUT MODELS
# ============================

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


# ============================
# CAREER PREDICTION
# ============================

@app.post("/predict-career")
def predict_career(data: ResumeInput):

    features = vectorizer.transform([data.text])
    prediction = model.predict(features)[0]
    career = label_encoder.inverse_transform([prediction])[0]
    confidence = float(model.predict_proba(features).max())

    return {"predicted_career": career, "confidence": confidence}


# ============================
# MENTOR MATCHING
# ============================

mentors = [
    {"name": "Aisha Sharma", "expertise": "Machine learning, python, data analytics, model building"},
    {"name": "Ritika Singh", "expertise": "UI UX design, user research, prototyping, figma"},
    {"name": "Neha Kapoor", "expertise": "Full stack development, react, node, databases"},
    {"name": "Sana Khan", "expertise": "Digital marketing, SEO, content strategy, branding"}
]

mentor_texts = [m["expertise"] for m in mentors]
mentor_model = None
mentor_embeddings = None


@app.on_event("startup")
def load_sbert_model():
    global mentor_model, mentor_embeddings
    print("🔥 Loading SBERT...")
    mentor_model = SentenceTransformer("paraphrase-MiniLM-L6-v2")
    mentor_embeddings = mentor_model.encode(mentor_texts, convert_to_tensor=True)
    print("✅ SBERT Loaded!")


@app.post("/match-mentor")
def match_mentor(data: MentorInput):

    user_emb = mentor_model.encode(data.text, convert_to_tensor=True)
    sims = util.pytorch_cos_sim(user_emb, mentor_embeddings)[0]

    idx = int(np.argmax(sims))
    mentor = mentors[idx]

    return {
        "mentor_name": mentor["name"],
        "expertise": mentor["expertise"],
        "similarity_score": float(sims[idx])
    }


# ============================
# SKILL GAP ANALYSIS
# ============================

required_skills = {
    "Data Science": ["python", "machine learning", "statistics", "data analysis", "pandas", "numpy"],
    "Web Development": ["html", "css", "javascript", "react", "nodejs"],
    "UI UX Design": ["figma", "wireframing", "user research", "prototyping"],
    "Full Stack Development": ["react", "nodejs", "mongodb", "express", "html", "css", "javascript"],
    "Digital Marketing": ["seo", "content strategy", "google analytics", "branding"]
}


def analyze_skill_gap(user_skills, career):
    career = career.strip()

    if career not in required_skills:
        return {"error": f"Career '{career}' not found."}

    required = set([s.lower() for s in required_skills[career]])
    user = set([s.lower() for s in user_skills])

    missing = list(required - user)
    matched = list(required & user)

    return {
        "career": career,
        "skills_provided": user_skills,
        "required_skills": required_skills[career],
        "matched_skills": matched,
        "missing_skills": missing,
        "gap_count": len(missing)
    }


@app.post("/skill-gap")
def skill_gap(data: SkillGapInput):
    return analyze_skill_gap(data.skills, data.career)


# ============================
# COURSE RECOMMENDATION
# ============================

class CourseRecommendInput(BaseModel):
    career: str
    skills: Optional[List[str]] = None
    missing_skills: Optional[List[str]] = None
    limit_per_skill: Optional[int] = 5


skill_resources = {
    "python": [
        {"title": "Python for Everybody", "platform": "Coursera", "link": "https://www.coursera.org/specializations/python"}
    ],
    "machine learning": [
        {"title": "Machine Learning by Andrew Ng", "platform": "Coursera", "link": "https://www.coursera.org/learn/machine-learning"}
    ],
    "statistics": [
        {"title": "Statistics with Python", "platform": "Coursera", "link": "https://www.coursera.org/specializations/statistics-with-python"}
    ],
    "pandas": [
        {"title": "Pandas Foundations", "platform": "DataCamp", "link": "https://www.datacamp.com/courses/pandas-foundations"}
    ],
    "numpy": [
        {"title": "NumPy Quickstart", "platform": "NumPy Docs", "link": "https://numpy.org/doc/stable/user/quickstart.html"}
    ],
}


def recommend_resources(missing_skills, limit=5):
    out = []
    for skill in missing_skills:
        skill_l = skill.lower()
        if skill_l in skill_resources:
            out.append({"skill": skill, "resources": skill_resources[skill_l][:limit]})
        else:
            out.append({"skill": skill, "resources": [{"title": "No curated resources yet"}]})
    return out


@app.post("/recommend-courses")
def recommend_courses(data: CourseRecommendInput):

    if data.missing_skills:
        missing = data.missing_skills
    else:
        gap = analyze_skill_gap(data.skills, data.career)
        missing = gap["missing_skills"]

    recs = recommend_resources(missing, data.limit_per_skill)

    return {"career": data.career, "missing_skills": missing, "recommendations": recs}


# ============================================================
# FREE SMART CAREER COACH (LOCAL FLAN-T5 MODEL)
# ============================================================


# ============================================================
# SMART CAREER COACH - FREE LOCAL MODEL (FLAN-T5 BASE)
# ============================================================

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Load ONCE (no downloading next time)
print("🔥 Loading FLAN-T5 Career Coach Model...")
coach_tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
coach_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
print("✅ FLAN-T5 Loaded Successfully!")


class SmartChatInput(BaseModel):
    message: str

class SmartChatResponse(BaseModel):
    reply: str


@app.post("/smart-career-coach", response_model=SmartChatResponse)
def smart_career_coach(data: SmartChatInput):

    prompt = (
        "You are HerApt's AI Career Coach designed to empower women. "
        "Provide emotional support, confidence building, clear career direction, "
        "skill suggestions, interview advice, and next steps.\n\n"
        f"User message: {data.message}\n\n"
        "Your response:"
    )

    try:
        inputs = coach_tokenizer(prompt, return_tensors="pt", truncation=True)
        outputs = coach_model.generate(
            **inputs,
            max_length=200,
            temperature=0.7,
        )
        reply = coach_tokenizer.decode(outputs[0], skip_special_tokens=True)

        return SmartChatResponse(reply=reply)

    except Exception as e:
        return SmartChatResponse(reply=f"Error: {str(e)}")

