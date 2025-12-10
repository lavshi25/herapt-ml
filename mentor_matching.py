
from sentence_transformers import SentenceTransformer, util
import numpy as np

# Load SBERT model
model = SentenceTransformer('paraphrase-MiniLM-L6-v2')

# Example mentor dataset (We can replace this later with real data)
mentors = [
    {
        "name": "Aisha Sharma",
        "expertise": "Machine learning, python, data analytics, model building"
    },
    {
        "name": "Ritika Singh",
        "expertise": "UI UX design, user research, prototyping, figma"
    },
    {
        "name": "Neha Kapoor",
        "expertise": "Full stack development, react, node, databases"
    },
    {
        "name": "Sana Khan",
        "expertise": "Digital marketing, SEO, content strategy, branding"
    }
]

# Create embeddings for mentor expertise
mentor_texts = [mentor["expertise"] for mentor in mentors]
mentor_embeddings = model.encode(mentor_texts, convert_to_tensor=True)

def match_mentor(user_text):
    # Encode user input
    user_embedding = model.encode(user_text, convert_to_tensor=True)

    # Compute similarity between user & each mentor
    similarities = util.pytorch_cos_sim(user_embedding, mentor_embeddings)[0]

    # Find best match index
    best_match_idx = int(np.argmax(similarities))

    return {
        "mentor_name": mentors[best_match_idx]["name"],
        "expertise": mentors[best_match_idx]["expertise"],
        "similarity_score": float(similarities[best_match_idx])
    }

# TEST RUN
if __name__ == "__main__":
    print("MAIN IS RUNNING...")
    user_goal = "I want help in python, machine learning and data analysis"
    result = match_mentor(user_goal)
    print(result)
