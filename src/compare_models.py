
import pandas as pd
import time

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# 1. Load Dataset
print("Loading dataset...")

df = pd.read_csv("dataset/english_cleaned.csv")
df = df.dropna(subset=["text", "label"])
df["text"] = df["text"].astype(str)
df = df[df["text"].str.strip() != ""]

X = df["text"]
y = df["label"]

# 2. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nDataset loaded successfully!")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# 3. TF-IDF Feature Extraction
print("\nConverting text into TF-IDF features...")

vectorizer = TfidfVectorizer(
    max_features=20000,
    stop_words="english",
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# 4. Define Models
models = {
    "Logistic Regression (Baseline)": LogisticRegression(
        max_iter=1000
    ),

    "Improved Logistic Regression": LogisticRegression(
        C=2.0,
        max_iter=1500,
        class_weight="balanced"
    ),

    "Multinomial Naive Bayes": MultinomialNB(
        alpha=0.5
    ),

    "Linear SVM": LinearSVC(
        C=1.0,
        class_weight="balanced",
        random_state=42
    )
}

# 5. Train and Evaluate
results = []

for name, model in models.items():

    print("\n" + "=" * 55)
    print("Training:", name)

    start_time = time.time()

    model.fit(X_train_tfidf, y_train)

    y_pred = model.predict(X_test_tfidf)

    training_time = round(time.time() - start_time, 2)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, pos_label="FAKE"
    )
    recall = recall_score(
        y_test, y_pred, pos_label="FAKE"
    )
    f1 = f1_score(
        y_test, y_pred, pos_label="FAKE"
    )

    results.append({
        "Model": name,
        "Accuracy": round(accuracy * 100, 2),
        "Fake Precision": round(precision * 100, 2),
        "Fake Recall": round(recall * 100, 2),
        "Fake F1 Score": round(f1 * 100, 2),
        "Time (seconds)": training_time
    })

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

# 6. Compare Results
results_df = pd.DataFrame(results)

print("\n\n========== FINAL MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

# 7. Save Results
results_df.to_csv(
    "models/model_comparison_results.csv",
    index=False
)

print("\nComparison results saved successfully!")
