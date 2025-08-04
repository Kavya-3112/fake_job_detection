# train_model.py
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
import os

# Load dataset
csv_path = "fake_job_postings.csv"
if not os.path.exists(csv_path):
    # Create a small sample dataset if not present
    data = {
        'description': [
            'Work from home, earn $1000 per day, no experience needed!',
            'Join our reputable company as a software engineer.',
            'Congratulations! You have won a job. Send your bank details.',
            'Looking for a data analyst with 2 years experience in Python.',
            'Urgent requirement! Pay fee to get your job confirmed.'
        ],
        'fraudulent': [1, 0, 1, 0, 1]
    }
    df = pd.DataFrame(data)
    df.to_csv(csv_path, index=False)
else:
    df = pd.read_csv(csv_path)

df = df[['description', 'fraudulent']].dropna()

# Features and labels
X = df['description']
y = df['fraudulent']

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
X_vec = vectorizer.fit_transform(X)

# Model
model = LogisticRegression()
model.fit(X_vec, y)

# Save model and vectorizer
model_dir = os.path.join(os.path.dirname(__file__), 'model')
os.makedirs(model_dir, exist_ok=True)
pickle.dump(model, open(os.path.join(model_dir, "fake_job_model.pkl"), "wb"))
pickle.dump(vectorizer, open(os.path.join(model_dir, "tfidf_vectorizer.pkl"), "wb"))
print(f"Model and vectorizer saved in '{model_dir}' directory.") 