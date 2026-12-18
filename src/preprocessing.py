import pandas as pd
import re

# Load English dataset
df = pd.read_csv("dataset/english_news.csv")

print("Original Dataset:", len(df))

# Remove missing values
df = df.dropna(subset=["text", "label"])

# Remove duplicate news
df = df.drop_duplicates(subset=["text"])

# Clean text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df["text"] = df["text"].apply(clean_text)

# Save cleaned dataset
df.to_csv("dataset/english_cleaned.csv", index=False)

print("Cleaned Dataset:", len(df))
print("\nLabel Distribution:")
print(df["label"].value_counts())

print("\nDataset saved successfully!")