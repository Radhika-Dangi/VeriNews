from flask import Flask, render_template, request, jsonify
import joblib
import re
import sqlite3
import json
from datetime import datetime

app = Flask(__name__)

# Load Calibrated Linear SVM Model
model = joblib.load("models/calibrated_svm_model.pkl")
vectorizer = joblib.load("models/calibrated_svm_vectorizer.pkl")
with open("models/evaluation_results.json", "r") as file:
    evaluation_results = json.load(file)

DATABASE = "verinews.db"


# Create database and table
def init_db():
    conn = sqlite3.connect(DATABASE)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            news TEXT NOT NULL,
            prediction TEXT NOT NULL,
            confidence REAL NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


init_db()


def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/evaluation")
def evaluation():
    return jsonify(evaluation_results)


@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json(silent=True) or {}
        news = data.get("news", "")

        if not isinstance(news, str):
            return jsonify({"error": "Invalid input format."}), 400

        news = news.strip()

        if not news:
            return jsonify({"error": "Please enter a news article."}), 400

        if len(news) < 30:
            return jsonify({"error": "Please enter a longer news article."}), 400

        cleaned_news = clean_text(news)

        if not cleaned_news:
            return jsonify({"error": "Please enter valid English text."}), 400

        news_vector = vectorizer.transform([cleaned_news])

        prediction = model.predict(news_vector)[0]

        probabilities = model.predict_proba(news_vector)[0]
        class_names = model.classes_

        confidence = float(
            probabilities[list(class_names).index(prediction)] * 100
        )

        # Save prediction in database
        conn = sqlite3.connect(DATABASE)

        conn.execute("""
            INSERT INTO predictions
            (news, prediction, confidence, created_at)
            VALUES (?, ?, ?, ?)
        """, (
            news,
            str(prediction),
            round(confidence, 2),
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))

        conn.commit()
        conn.close()

        return jsonify({
            "prediction": str(prediction),
            "confidence": round(confidence, 2),
            "message": "Model analysis completed.",
            "disclaimer": "This is an AI prediction, not independent fact verification."
        })

    except Exception:
        app.logger.exception("Prediction error")

        return jsonify({
            "error": "Unable to analyze the article. Please try again."
        }), 500


# Get prediction history
@app.route("/history", methods=["GET"])
def history():

    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row

    rows = conn.execute("""
        SELECT * FROM predictions
        ORDER BY id DESC
        LIMIT 20
    """).fetchall()

    conn.close()

    return jsonify([dict(row) for row in rows])


# Get dashboard statistics
@app.route("/dashboard-stats", methods=["GET"])
def dashboard_stats():

    conn = sqlite3.connect(DATABASE)

    total = conn.execute(
        "SELECT COUNT(*) FROM predictions"
    ).fetchone()[0]

    fake = conn.execute(
        "SELECT COUNT(*) FROM predictions WHERE prediction='FAKE'"
    ).fetchone()[0]

    real = conn.execute(
        "SELECT COUNT(*) FROM predictions WHERE prediction='REAL'"
    ).fetchone()[0]

    conn.close()

    return jsonify({
        "total": total,
        "fake": fake,
        "real": real
    })


if __name__ == "__main__":
    app.run(debug=True)