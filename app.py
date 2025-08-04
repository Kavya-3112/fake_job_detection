# app.py
from flask import Flask, render_template, request
import pickle
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import re
import nltk

# Download NLTK resources if not already present
try:
    stop_words = set(stopwords.words('english'))
except LookupError:
    nltk.download('stopwords')
    stop_words = set(stopwords.words('english'))
try:
    lemmatizer = WordNetLemmatizer()
except LookupError:
    nltk.download('wordnet')
    lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return ' '.join(tokens)

def predict_job(title, description, requirements='', benefits=''):
    full_text = f"{title} {description} {requirements} {benefits}"
    cleaned = clean_text(full_text)
    vect = vectorizer.transform([cleaned])
    result = model.predict(vect)[0]
    return "🟢 Genuine Job Posting" if result == 0 else "🔴 Fake Job Posting"

app = Flask(__name__)

model = pickle.load(open("model/fake_job_model.pkl", "rb"))
vectorizer = pickle.load(open("model/tfidf_vectorizer.pkl", "rb"))

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    title = request.form.get("title", "")
    description = request.form.get("description", "")
    requirements = request.form.get("requirements", "")
    benefits = request.form.get("benefits", "")
    prediction = predict_job(title, description, requirements, benefits)
    return render_template("result.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
