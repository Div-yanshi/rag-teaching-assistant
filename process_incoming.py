# Step 8: find the 5 best chunks for a question, then let an LLM write the answer from them
import time

import joblib
import numpy as np
import requests
from sklearn.metrics.pairwise import cosine_similarity

EMBEDDINGS_FILE = "embeddings_merged.joblib"  # the 30-second chunks from step 7b
LLM_MODEL = "llama3.2"                        # runs on this laptop in Ollama
TOP_K = 5                                     # how many chunks the LLM gets to read


def create_embeddings(texts):
    r = requests.post("http://localhost:11434/api/embed",
                      json={"model": "bge-m3", "input": texts})
    r.raise_for_status()
    return r.json()["embeddings"]


def ask_llm(prompt):
    # /api/generate: send one prompt, get the model's whole answer back ("stream": False)
    r = requests.post("http://localhost:11434/api/generate",
                      json={"model": LLM_MODEL, "prompt": prompt, "stream": False})
    r.raise_for_status()
    return r.json()["response"]


def fmt(seconds):
    # 995.8 -> "16:35"
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


df = joblib.load(EMBEDDINGS_FILE)
all_embeddings = np.vstack(df["embedding"])

while True:
    question = input("\nAsk a question (or press Enter to quit): ").strip()
    if not question:
        break
    start = time.time()

    # 1. Retrieval: the TOP_K chunks closest in meaning to the question
    question_embedding = create_embeddings([question])[0]
    similarities = cosine_similarity([question_embedding], all_embeddings)[0]
    best = similarities.argsort()[::-1][:TOP_K]

    # 2. Augmentation: write those chunks into the prompt as plain lines, with readable timestamps
    context = "\n".join(
        f"- Tutorial {df.iloc[i]['number']}, {fmt(df.iloc[i]['start'])} to {fmt(df.iloc[i]['end'])}: "
        f"{df.iloc[i]['text'].strip()}"
        for i in best
    )
    prompt = f"""You are a teaching assistant for Harry's Sigma Web Development course (Hindi videos, translated to English).
Here are parts of the course videos that may answer the student's question:

{context}

Student's question: "{question}"

Answer in a friendly way in 3 to 6 sentences: explain briefly, then tell the student which tutorial and timestamp to watch.
Use only the parts above. If they don't answer the question, or the question isn't about this course, say that you can only help with what this course teaches."""

    with open("prompt.txt", "w", encoding="utf-8") as f:
        f.write(prompt)  # open this file to see exactly what the LLM received

    # 3. Generation: the LLM writes the answer from the chunks
    print("Thinking...")
    answer = ask_llm(prompt)
    print("\n" + answer)
    print(f"\n({time.time() - start:.0f} s)")