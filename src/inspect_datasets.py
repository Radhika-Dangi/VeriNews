import pandas as pd
from pathlib import Path

base = Path("dataset")

# Read English dataset
english = pd.read_csv(base / "english_news.csv")

# Hindi dataset location
folder = base / "Hindi-Dataset" / "Hindi-Fake-News-Detection-Dataset-master"

# Read Hindi datasets
authentic = pd.read_excel(folder / "authentic.xlsx")
fake = pd.read_excel(folder / "fake.xlsx")

datasets = {
    "ENGLISH": english,
    "HINDI AUTHENTIC": authentic,
    "HINDI FAKE": fake
}

# Inspect datasets
for name, df in datasets.items():

    print("\n" + "=" * 50)
    print("DATASET:", name)
    print("=" * 50)

    print("Total Records:", len(df))
    print("Columns:", df.columns.tolist())

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nSample News:")
    print(df.head(1).to_string(index=False))