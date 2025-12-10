
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import re


df = pd.read_csv("UpdatedResumeDataSet.csv", encoding='latin1')


def clean_text(text):
    text = re.sub(r'http\S+', '', text)  
    text = re.sub(r'[^a-zA-Z ]', '', text)  
    text = text.lower()  
    return text


df["cleaned_resume"] = df["Resume"].apply(clean_text)


le = LabelEncoder()
df["category_encoded"] = le.fit_transform(df["Category"])


vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
X = vectorizer.fit_transform(df["cleaned_resume"])


y = df["category_encoded"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print("Model Accuracy:", acc)


sample_resume = ["Proficient in python, machine learning, pandas, numpy, data analysis"]
sample_features = vectorizer.transform(sample_resume)
prediction = model.predict(sample_features)

print("Predicted Category:", le.classes_[prediction[0]])

import joblib

joblib.dump(model, "career_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")
joblib.dump(le, "label_encoder.pkl")

print("Model and vectorizer saved successfully!")

