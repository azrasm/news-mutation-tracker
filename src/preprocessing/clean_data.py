import gc
import json
import re
import time
import pandas as pd
from bs4 import BeautifulSoup

start_time = time.time()

file_paths = [
    "data/portal_a.jsonl",
    "data/portal_b.jsonl",
    "data/portal_c.jsonl",
    "data/portal_d.jsonl",
    "data/portal_e.jsonl",
    "data/portal_f.jsonl",
    "data/portal_g.jsonl",
    "data/portal_h.jsonl",
    "data/portal_i.jsonl",
]


def clean_text(raw_text: str) -> str:
    if not isinstance(raw_text, str):
        return ""
    if "<" in raw_text and ">" in raw_text:
        text = BeautifulSoup(raw_text, "html.parser").get_text(separator=" ")
    else:
        text = raw_text
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


print("1/4 Učitavanje fajlova...")
dfs = [pd.read_json(path, lines=True) for path in file_paths]
df = pd.concat(dfs, ignore_index=True)
del dfs
gc.collect()

print(f"    Ukupno učitano članaka: {len(df)}")
print(df["portal_id"].value_counts().to_dict())

print("\n2/4 Čišćenje naslova i teksta...")
df["clean_title"] = df["title"].apply(clean_text)
df["clean_text"] = df["text"].apply(clean_text)

df = df[df["clean_title"].str.len() > 10]
df = df[df["clean_text"].str.len() > 100]

print("3/4 Normalizacija datuma i uklanjanje duplikata...")
try:
    df["timestamp_utc"] = pd.to_datetime(
        df["published_at"], format="mixed", errors="coerce", utc=True
    )
except TypeError:
    df["timestamp_utc"] = pd.to_datetime(df["published_at"], errors="coerce", utc=True)

invalid_dates = df["timestamp_utc"].isna().sum()
print(f"    Izbačeno članaka bez validnog datuma: {invalid_dates}")
df = df.dropna(subset=["timestamp_utc"])

# Uklanjanje duplikata po URL-u SAMO za redove koji imaju URL
has_url = df["url"].notna() & (df["url"].astype(str).str.strip() != "")
df_with_url = df[has_url].drop_duplicates(subset=["url"])
df_without_url = df[~has_url]
df = pd.concat([df_with_url, df_without_url], ignore_index=True)
del df_with_url, df_without_url
gc.collect()

# Uklanjanje duplikata po istom portalu i istom naslovu
df = df.drop_duplicates(subset=["portal_id", "clean_title"])

# Hronološko sortiranje i dodjela globalnog ID-a
df = df.sort_values("timestamp_utc").reset_index(drop=True)
df["article_id"] = df.index

columns_to_keep = [
    "article_id",
    "id",
    "portal_id",
    "category",
    "timestamp_utc",
    "clean_title",
    "clean_text",
    "url",
]
df = df[columns_to_keep]
df["timestamp_utc"] = df["timestamp_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
gc.collect()

print(f"\n4/4 Snimanje {len(df)} čistih članaka...")
with open("data/cleaned_news.jsonl", "w", encoding="utf-8") as f:
    for row in zip(*(df[col] for col in columns_to_keep)):
        record = {
            col: (None if pd.isna(val) else val)
            for col, val in zip(columns_to_keep, row)
        }
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

print(f"\nGotovo za {time.time() - start_time:.1f} sekundi!")
print("\nBroj članaka po portalu nakon čišćenja:")
print(df["portal_id"].value_counts())
print(f"\nVremenski raspon podataka: od {df['timestamp_utc'].min()} do {df['timestamp_utc'].max()}")