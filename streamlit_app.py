import streamlit as st
import joblib
import re
import sqlite3
import json
import pandas as pd
import plotly.express as px

from pathlib import Path
from datetime import datetime


# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="VeriNews | News Intelligence",
    page_icon="🔎",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "calibrated_svm_model.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "calibrated_svm_vectorizer.pkl"
EVALUATION_PATH = BASE_DIR / "models" / "evaluation_results.json"
COMPARISON_PATH = BASE_DIR / "models" / "model_comparison_results.csv"

DATABASE = BASE_DIR / "verinews.db"


# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    with open(EVALUATION_PATH, "r") as f:
        evaluation = json.load(f)

    return model, vectorizer, evaluation


try:

    model, vectorizer, evaluation = load_model()

except Exception as e:

    st.error(f"Model loading error: {e}")
    st.stop()


# ==========================================
# DATABASE
# ==========================================

def init_db():

    conn = sqlite3.connect(str(DATABASE))

    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            news TEXT,
            prediction TEXT,
            confidence REAL,
            created_at TEXT
        )
    """)

    conn.commit()
    conn.close()


def save_prediction(news, prediction, confidence):

    conn = sqlite3.connect(str(DATABASE))

    conn.execute("""
        INSERT INTO predictions
        (news, prediction, confidence, created_at)
        VALUES (?, ?, ?, ?)
    """, (
        news,
        prediction,
        confidence,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    conn.commit()
    conn.close()


def get_history():

    conn = sqlite3.connect(str(DATABASE))

    df = pd.read_sql_query("""
        SELECT id, news, prediction, confidence, created_at
        FROM predictions
        ORDER BY id DESC
        LIMIT 100
    """, conn)

    conn.close()

    return df


init_db()


# ==========================================
# TEXT PREPROCESSING
# ==========================================

def clean_text(text):

    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ==========================================
# PREDICTION
# ==========================================

def get_label(prediction):

    value = str(prediction).strip().upper()

    if value in ["REAL", "1"]:
        return "REAL"

    elif value in ["FAKE", "0"]:
        return "FAKE"

    return value


def predict_news(news):

    cleaned = clean_text(news)

    transformed = vectorizer.transform([cleaned])

    prediction = model.predict(transformed)[0]

    probabilities = model.predict_proba(transformed)[0]

    predicted_index = list(model.classes_).index(prediction)

    confidence = float(probabilities[predicted_index]) * 100

    result = get_label(prediction)

    save_prediction(news, result, confidence)

    return result, confidence


# ==========================================
# DARK PREMIUM CSS
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #080d1a;
    color: #f8fafc;
}

/* Main area */

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background: #10182b;
    border-right: 1px solid #25324d;
}

[data-testid="stSidebar"] * {
    color: #e2e8f0 !important;
}

/* Top navigation */

[data-testid="stRadio"] > div {
    gap: 10px;
}

[data-testid="stRadio"] label {
    background: #131e34;
    border: 1px solid #273957;
    border-radius: 9px;
    padding: 9px 16px;
    color: #dbeafe !important;
}

/* Headings */

h1, h2, h3 {
    color: #f8fafc !important;
}

p, label {
    color: #cbd5e1;
}

/* Brand */

.brand {
    font-size: 32px;
    font-weight: 800;
    letter-spacing: -1px;
    color: #ffffff;
}

.brand span {
    color: #8b7bff;
}

/* Hero */

.hero {
    background: linear-gradient(120deg, #172b52, #33266e, #171b42);
    border: 1px solid #4753a3;
    border-radius: 22px;
    padding: 42px;
    margin: 20px 0;
}

.hero h1 {
    font-size: 42px;
    font-weight: 800;
    color: white !important;
}

.hero p {
    font-size: 16px;
    color: #dbeafe;
    max-width: 650px;
}

/* Cards */

.card {
    background: linear-gradient(145deg, #131e34, #10182a);
    border: 1px solid #283956;
    border-radius: 16px;
    padding: 23px;
    min-height: 125px;
}

.card-title {
    font-size: 13px;
    color: #94a3b8;
    font-weight: 600;
}

.card-value {
    font-size: 30px;
    color: #ffffff;
    font-weight: 800;
    margin-top: 10px;
}

.card-icon {
    font-size: 22px;
}

/* News cards */

.news-card {
    background: #131e34;
    border: 1px solid #293b5b;
    border-radius: 15px;
    padding: 23px;
    min-height: 170px;
}

.news-card h3 {
    color: #a5b4fc !important;
    font-size: 18px;
}

.news-card p {
    color: #cbd5e1;
    font-size: 14px;
}

/* Result */

.real-result {
    background: #092d27;
    border: 1px solid #10b981;
    border-radius: 18px;
    padding: 30px;
    text-align: center;
}

.fake-result {
    background: #351820;
    border: 1px solid #ef4444;
    border-radius: 18px;
    padding: 30px;
    text-align: center;
}

/* Buttons */

.stButton > button {
    background: linear-gradient(90deg, #4658dc, #8756e8);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    padding: 12px;
    width: 100%;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #3545b8, #7041cb);
    color: white;
}

/* Text area */

textarea {
    background: #111c30 !important;
    color: white !important;
    border: 1px solid #33476b !important;
    border-radius: 12px !important;
}

/* Input */

[data-testid="stMetric"] {
    background: #131e34;
    border: 1px solid #293b5b;
    border-radius: 13px;
    padding: 15px;
}

/* Dataframe */

[data-testid="stDataFrame"] {
    border: 1px solid #293b5b;
    border-radius: 12px;
}

/* Footer */

.footer {
    text-align: center;
    color: #64748b;
    padding: 25px;
    border-top: 1px solid #26344e;
    margin-top: 40px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# HEADER
# ==========================================

col1, col2 = st.columns([2, 1])

with col1:

    st.markdown("""
    <div class="brand">🔎 Veri<span>News</span></div>
    <p style="color:#94a3b8; margin-top:-5px;">
        NEWS INTELLIGENCE & AI VERIFICATION PLATFORM
    </p>
    """, unsafe_allow_html=True)

with col2:

    st.markdown("""
    <div style="text-align:right; padding-top:12px;">
        <span style="color:#34d399;">● SYSTEM ACTIVE</span>
    </div>
    """, unsafe_allow_html=True)


st.markdown("---")


# ==========================================
# NAVIGATION
# ==========================================

page = st.radio(
    "Navigation",
    [
        "🏠 Home",
        "🔍 Analyze News",
        "📊 Analytics",
        "📜 History",
        "ℹ️ About"
    ],
    horizontal=True,
    label_visibility="collapsed"
)


# ==========================================
# HOME PAGE
# ==========================================

if page == "🏠 Home":

    history = get_history()

    total = len(history)

    fake = int((history["prediction"] == "FAKE").sum()) if total else 0
    real = int((history["prediction"] == "REAL").sum()) if total else 0

    st.markdown("""
    <div class="hero">
        <h1>Truth Matters.<br>Verify Every Story.</h1>
        <p>
            Explore the power of Artificial Intelligence and
            Natural Language Processing to analyze news content.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Platform Overview")

    c1, c2, c3, c4 = st.columns(4)

    cards = [
        (c1, "🎯", "Model Accuracy", f"{evaluation.get('accuracy', 0)}%"),
        (c2, "📚", "Total Analyses", total),
        (c3, "🚨", "Fake Predictions", fake),
        (c4, "📰", "Real Predictions", real)
    ]

    for col, icon, title, value in cards:

        with col:

            st.markdown(f"""
            <div class="card">
                <div class="card-icon">{icon}</div>
                <div class="card-title">{title}</div>
                <div class="card-value">{value}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("### Explore News Intelligence")

    a, b = st.columns(2)

    with a:

        st.markdown("""
        <div class="news-card">
            <h3>🔍 AI News Analyzer</h3>
            <p>
                Analyze English news articles using our trained
                machine learning classification model.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with b:

        st.markdown("""
        <div class="news-card">
            <h3>📊 Model Analytics</h3>
            <p>
                Explore model accuracy, precision, recall,
                F1 score and evaluation charts.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("### How It Works")

    x1, x2, x3 = st.columns(3)

    with x1:
        st.markdown("""
        <div class="news-card">
            <h3>01. News Input</h3>
            <p>Enter an English news article or headline.</p>
        </div>
        """, unsafe_allow_html=True)

    with x2:
        st.markdown("""
        <div class="news-card">
            <h3>02. NLP Processing</h3>
            <p>TF-IDF converts the text into numerical features.</p>
        </div>
        """, unsafe_allow_html=True)

    with x3:
        st.markdown("""
        <div class="news-card">
            <h3>03. AI Prediction</h3>
            <p>The trained model classifies the news as REAL or FAKE.</p>
        </div>
        """, unsafe_allow_html=True)


# ==========================================
# ANALYZE NEWS
# ==========================================

elif page == "🔍 Analyze News":

    st.markdown("# 🔍 AI News Intelligence")

    st.markdown(
        "Analyze news content using Natural Language Processing."
    )

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("### Enter News Article")

    news = st.text_area(
        "News Content",
        height=230,
        placeholder="Paste your English news article here..."
    )

    st.caption("Currently supported language: English")

    if st.button("🚀 ANALYZE NEWS"):

        if not news.strip():

            st.warning("Please enter some news content.")

        elif len(news.strip()) < 30:

            st.warning("Please enter at least 30 characters.")

        elif not re.search(r"[a-zA-Z]", news):

            st.warning("Please enter English news content.")

        else:

            with st.spinner("AI is analyzing your news..."):

                result, confidence = predict_news(news)

            st.markdown("<br>", unsafe_allow_html=True)

            st.markdown("## Analysis Result")

            if result == "REAL":

                st.markdown("""
                <div class="real-result">
                    <h1>🟢 REAL NEWS</h1>
                    <h3>The model classified this content as REAL.</h3>
                </div>
                """, unsafe_allow_html=True)

            elif result == "FAKE":

                st.markdown("""
                <div class="fake-result">
                    <h1>🔴 FAKE NEWS</h1>
                    <h3>The model classified this content as FAKE.</h3>
                </div>
                """, unsafe_allow_html=True)

            else:

                st.warning(f"Model returned an unexpected label: {result}")

            st.markdown("<br>", unsafe_allow_html=True)

            st.markdown("### Model Confidence")

            st.progress(min(confidence / 100, 1.0))

            st.markdown(
                f"### {confidence:.2f}%"
            )

            st.caption(
                "This is the model's estimated probability for its predicted class, "
                "not independent proof of the news being true or false."
            )

            st.success("Analysis saved in prediction history.")


# ==========================================
# ANALYTICS
# ==========================================

elif page == "📊 Analytics":

    st.markdown("# 📊 Model Analytics")

    st.write("Performance evaluation of the trained machine learning model.")

    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        (c1, "Accuracy", evaluation.get("accuracy", 0)),
        (c2, "Precision", evaluation.get("fake_precision", 0)),
        (c3, "Recall", evaluation.get("fake_recall", 0)),
        (c4, "F1 Score", evaluation.get("fake_f1_score", 0))
    ]

    for col, label, value in metrics:

        with col:
            st.metric(label, f"{value}%")

    st.markdown("<br>", unsafe_allow_html=True)

    left, right = st.columns(2)

    with left:

        st.markdown("### Model Comparison")

        if COMPARISON_PATH.exists():

            comparison = pd.read_csv(COMPARISON_PATH)

            fig = px.bar(
                comparison,
                x="Model",
                y="Accuracy",
                color="Model",
                text="Accuracy",
                title="Accuracy of Different Models"
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#10182b",
                plot_bgcolor="#10182b",
                showlegend=False
            )

            st.plotly_chart(fig, use_container_width=True)

        else:

            st.info("Model comparison data is unavailable.")

    with right:

        st.markdown("### Confusion Matrix")

        matrix = evaluation.get(
            "confusion_matrix",
            [[0, 0], [0, 0]]
        )

        fig = px.imshow(
            matrix,
            text_auto=True,
            color_continuous_scale="Purples",
            title="Actual vs Predicted Classes"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#10182b",
            plot_bgcolor="#10182b",
            xaxis_title="Predicted Class",
            yaxis_title="Actual Class"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "Class 1 and Class 2 are displayed because the saved "
            "evaluation file does not specify the label order."
        )

    st.markdown("---")

    st.markdown("### Model Information")

    st.write("**Model:** Calibrated Linear SVM")
    st.write("**Feature Extraction:** TF-IDF")
    st.write("**Task:** Binary Text Classification")
    st.write("**Training Time:**", evaluation.get("training_time", "N/A"), "seconds")


# ==========================================
# HISTORY
# ==========================================

elif page == "📜 History":

    st.markdown("# 📜 News Analysis History")

    history = get_history()

    if history.empty:

        st.info("No news has been analyzed yet.")

    else:

        st.metric("Total Analyses", len(history))

        search_text = st.text_input(
            "🔎 Search news history",
            placeholder="Search article text..."
        )

        if search_text:

            history = history[
                history["news"].str.contains(
                    search_text,
                    case=False,
                    na=False
                )
            ]

        st.dataframe(
            history,
            use_container_width=True,
            hide_index=True
        )

        csv = history.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download CSV",
            data=csv,
            file_name="verinews_history.csv",
            mime="text/csv"
        )


# ==========================================
# ABOUT
# ==========================================

elif page == "ℹ️ About":

    st.markdown("# ℹ️ About VeriNews")

    st.markdown("""
    <div class="hero">
        <h1>VeriNews</h1>
        <p>
            Fake News Detection Using Natural Language Processing
            and Machine Learning.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Project Objective")

    st.write("""
    VeriNews is an AI and Machine Learning project designed
    to classify English news articles into REAL and FAKE categories.

    It uses text preprocessing, TF-IDF feature extraction and
    a trained machine learning classification model.
    """)

    st.markdown("### Technology Stack")

    technologies = pd.DataFrame({
        "Technology": [
            "Python",
            "NLP",
            "TF-IDF",
            "Calibrated Linear SVM",
            "Streamlit",
            "SQLite",
            "Plotly",
            "Joblib"
        ],
        "Purpose": [
            "Programming language",
            "Text processing",
            "Feature extraction",
            "News classification",
            "Web dashboard",
            "Prediction storage",
            "Data visualization",
            "Model loading"
        ]
    })

    st.dataframe(
        technologies,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Project Details")

    st.write("**Project Name:** VeriNews")
    st.write("**Domain:** Artificial Intelligence and Machine Learning")
    st.write("**Current Language:** English")
    st.write("**API:** No external API used")
    st.write("**Database:** SQLite")
    st.write("**Interface:** Streamlit")

    st.info(
        "Hindi language support is planned for a future version. "
        "The current working model supports English."
    )

    st.warning(
        "This is an educational ML project. Model predictions "
        "are not a substitute for independent fact-checking."
    )


# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    <h3>🔎 VeriNews</h3>
    <p>AI-Powered News Intelligence Platform</p>
    <p>Fake News Detection Using NLP & Machine Learning</p>
    <small>Minor Project | AI & ML</small>
</div>
""", unsafe_allow_html=True)