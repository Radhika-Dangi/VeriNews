import pandas as pd

# Load English dataset
english = pd.read_csv("dataset/english_news.csv")

print("\nENGLISH DATASET SAMPLE")
print("=" * 50)

print("\nREAL NEWS:")
print(english[english["label"] == "REAL"]["text"].head(2).to_string(index=False))

print("\nFAKE NEWS:")
print(english[english["label"] == "FAKE"]["text"].head(2).to_string(index=False))