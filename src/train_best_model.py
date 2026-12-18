
import pandas as pd
import joblib
import os
import time

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load dataset
print("Loading dataset...")

df = pd.read_csv("dataset/english_cleaned.csv")
df = df.dropna(subset=["text", "label"])
df["text"] = df["text"].astype(str)
df = df[df["text"].str.strip() != ""]

X = df["text"]
y = df["label"]

# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. TF-IDF
print("Extracting TF-IDF features...")

vectorizer = TfidfVectorizer(
    max_features=20000,
    stop_words="english",
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# 4. Linear SVM with probability calibration
print("Training Calibrated Linear SVM...")

start_time = time.time()

base_model = LinearSVC(
    C=1.0,
    class_weight="balanced",
    random_state=42
)

model = CalibratedClassifierCV(
    estimator=base_model,
    method="sigmoid",
    cv=3
)

model.fit(X_train_tfidf, y_train)

training_time = round(time.time() - start_time, 2)

# 5. Predictions
y_pred = model.predict(X_test_tfidf)

# 6. Evaluation
print("\nTraining completed!")
print("Training time:", training_time, "seconds")

print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 7. Save new model separately
os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/calibrated_svm_model.pkl"
)

joblib.dump(
    vectorizer,
    "models/calibrated_svm_vectorizer.pkl"
)

print("\nCalibrated SVM Model Saved Successfully!")