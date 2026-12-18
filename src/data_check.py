from pathlib import Path
import pandas as pd

DATA_PATH = Path("dataset/combined_news.csv")
REQUIRED_COLUMNS = {"text", "label", "language"}

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. Read dataset/README.md first."
        )

    df = pd.read_csv(DATA_PATH)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df.dropna(subset=["text", "label", "language"]).copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["language"] = df["language"].astype(str).str.strip().str.lower()

    print("Dataset shape:", df.shape)
    print("\nLabel counts:\n", df["label"].value_counts())
    print("\nLanguage counts:\n", df["language"].value_counts())
    print("\nMissing values:\n", df[list(REQUIRED_COLUMNS)].isna().sum())

    unexpected_labels = set(df["label"]) - {"fake", "real"}
    unexpected_languages = set(df["language"]) - {"en", "hi"}
    if unexpected_labels:
        print("\nUnexpected labels:", unexpected_labels)
    if unexpected_languages:
        print("\nUnexpected language codes:", unexpected_languages)

if __name__ == "__main__":
    main()
