import joblib
import re

# Load saved model and vectorizer
model = joblib.load("models/fake_news_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

print("===== FAKE NEWS DETECTION SYSTEM =====")

# Take news input
news = input("\nEnter News Article: ")

# Clean input
news = news.lower()
news = re.sub(r"http\S+|www\S+", "", news)
news = re.sub(r"[^a-zA-Z0-9\s]", "", news)
news = re.sub(r"\s+", " ", news).strip()

# Convert text into TF-IDF
news_vector = vectorizer.transform([news])

# Predict
prediction = model.predict(news_vector)[0]

print("\nPrediction Result:")

if prediction == "FAKE":
    print("⚠️ This News is predicted as FAKE.")
else:
    print("This News is predicted as REAL.")