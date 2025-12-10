HerApt – Machine Learning Service (FastAPI Microservice)

This repository contains the Machine Learning microservice for the HerApt platform.
It provides career prediction, mentor matching, skill-gap analysis, and course recommendations through a FastAPI backend.

🚀 Features
1. Career Prediction

ML model trained using TF-IDF + Logistic Regression.

Predicts the most suitable career field based on a user's text/profile.

Returns:

Predicted career

Confidence score

2. Mentor Matching (SBERT)

Uses Sentence Transformers (paraphrase-MiniLM-L6-v2).

Computes semantic similarity between:

User goals / interests

Mentor expertise list

Returns:

Best mentor

Similarity score

3. Skill Gap Analysis

Compares user skills with required skills for:

Data Science

Web Development

UI/UX

Full-Stack

Digital Marketing

Returns:

Missing skills

Matched skills

Required skills

Gap count

4. Course Recommendation System

Rule-based recommender using curated resource lists.

Generates course suggestions based on missing skills.

Supports:

Coursera

Udemy

YouTube

DataCamp

📂 Folder Structure
HERAPT-ML/
│
├── api.py                  # FastAPI Application
├── career_model.pkl        # Trained ML career prediction model
├── tfidf_vectorizer.pkl    # TF-IDF Vectorizer
├── label_encoder.pkl       # Label encoder for careers
├── venv/                   # Virtual environment (ignored in git)
└── requirements.txt        # Python dependencies

⚙️ Setup Instructions
1. Clone the Repository
git clone https://github.com/<your-username>/herapt-ml.git
cd herapt-ml

2. Create Virtual Environment
python -m venv venv
venv\Scripts\activate

3. Install Dependencies
pip install -r requirements.txt

4. Run FastAPI Server
uvicorn api:app --reload


Server will start at:
👉 http://127.0.0.1:8000

Swagger docs:
👉 http://127.0.0.1:8000/docs

🧪 API Endpoints
1. Career Prediction

POST /predict-career

{
  "text": "I love coding, data, and analysis."
}

2. Mentor Matching

POST /match-mentor

{
  "text": "I want to learn machine learning"
}

3. Skill Gap Analysis

POST /skill-gap

{
  "career": "Data Science",
  "skills": ["python", "pandas"]
}

4. Course Recommendations

POST /recommend-courses

{
  "career": "Data Science",
  "skills": ["python", "pandas"]
}

🧠 Models Used
Feature	Model
Career Prediction	Logistic Regression + TF-IDF
Mentor Matching	Sentence Transformers (MiniLM)
Skill Gap Engine	Rule-based mapping
Course Recommender	Rule-based curated dataset
📌 Notes

This service acts as a microservice to be consumed by the HerApt frontend + backend.

All endpoints return JSON responses.

venv/ should not be committed to GitHub (already added to .gitignore).
