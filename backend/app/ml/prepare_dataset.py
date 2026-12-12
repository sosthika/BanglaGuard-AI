
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data" / "raw"
OUTPUT = BASE / "data" / "cleaned_news.csv"

fake = pd.read_excel(
    RAW / "Bangla_Fake_News_Dataset.xlsx"
)

real = pd.read_excel(
    RAW / "Bangla_Real_News_Dataset.xlsx"
)

# Keep original source information for auditing
fake["target"] = 0
real["target"] = 1

# Remove future-dated real records
real["Date"] = pd.to_datetime(real["Date"], errors="coerce")
real = real[real["Date"] <= pd.Timestamp("2026-12-11")]

# Normalize text
for df in [fake, real]:
    df["Headline"] = df["Headline"].fillna("").astype(str).str.strip()
    df["Content"] = df["Content"].fillna("").astype(str).str.strip()
    df["Source"] = df["Source"].fillna("").astype(str).str.strip()
    df["F-Type"] = df["F-Type"].fillna("").astype(str).str.strip()

# Keep satire separate; do not label it as false news
fake = fake[fake["F-Type"].str.lower() != "satire"]

# Combine the two datasets
combined = pd.concat([fake, real], ignore_index=True)

# Remove empty text
combined = combined[
    (combined["Headline"] != "") &
    (combined["Content"] != "")
]

# Remove exact duplicate content within each class
combined = combined.drop_duplicates(
    subset=["Content", "target"]
)

# Model text candidate: headline + content
combined["text"] = (
    combined["Headline"] + " " + combined["Content"]
).str.strip()

# Preserve useful audit columns
columns = [
    "text",
    "Headline",
    "Content",
    "target",
    "Source",
    "F-Type",
    "Date"
]

combined[columns].to_csv(
    OUTPUT,
    index=False,
    encoding="utf-8-sig"
)

print("DATASET PREPARATION COMPLETE")
print("Output:", OUTPUT)
print("Total records:", len(combined))
print("\nClass distribution:")
print(combined["target"].value_counts().sort_index())
print("\nFake types:")
print(combined[combined["target"] == 0]["F-Type"].value_counts())
print("\nFuture-dated records excluded: 1")
