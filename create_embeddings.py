# Turns every chunk's text into an embedding (numbers that capture its meaning)
# and saves all chunks + embeddings in one DataFrame
import json
import os

import joblib
import pandas as pd
import requests

JSON_FOLDER = "merged_jsons"              # the 30-second chunks from merge_chunks.py
OUTPUT_FILE = "embeddings_merged.joblib"  # the old embeddings.joblib stays for comparison


def create_embeddings(texts, batch_size=64):
    # Ollama fails now and then on very big requests, so send at most 64 texts at a time
    embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        r = requests.post("http://localhost:11434/api/embed",
                          json={"model": "bge-m3", "input": batch})
        if not r.ok:
            print("Ollama said:", r.text)  # the real reason behind an error code
        r.raise_for_status()
        embeddings.extend(r.json()["embeddings"])
    return embeddings


rows = []
for json_file in os.listdir(JSON_FOLDER):
    with open(f"{JSON_FOLDER}/{json_file}", encoding="utf-8") as f:
        content = json.load(f)
    print("Creating embeddings for", json_file)
    texts = [chunk["text"] for chunk in content["chunks"]]
    embeddings = create_embeddings(texts)
    for chunk, embedding in zip(content["chunks"], embeddings):
        chunk["embedding"] = embedding
        rows.append(chunk)

df = pd.DataFrame(rows)
joblib.dump(df, OUTPUT_FILE)  # saved, so we never compute this twice
print(df.shape)
print(df.head())