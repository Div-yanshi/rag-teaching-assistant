# RAG Teaching Assistant

Ask a question about a video course and get a short answer **plus the exact video and timestamp to watch**.

It is built on 10 Hindi lectures (2 h 54 min) of CodeWithHarry's *Sigma Web Development* course:

- the speech is transcribed and translated to English with **Whisper**
- it is indexed with **bge-m3** embeddings and searched with **cosine similarity**
- a local LLM (**Llama 3.2** via **Ollama**) writes the answer using only the retrieved parts of the course

This is **retrieval-augmented generation (RAG)**.

<!-- Add a short demo GIF here, for example: ![Demo](docs/demo.gif) -->

## Demo

```text
Ask a question (or press Enter to quit): What is the difference between inline and block elements?
Thinking...

The difference between inline and block elements is that inline elements take only the required width,
while block elements take the full width of the screen. Block elements are displayed as separate blocks,
whereas inline elements are displayed inline with other elements. This difference in display behavior is
controlled by the display property in CSS.

To learn more about this, I recommend watching Tutorial 8, 0:00 to 0:34, where the instructor explains the
concept of inline and block elements in detail.

(44 s)
```

## How it works

The project has two phases:

- **Indexing** runs once and turns the videos into searchable chunks.
- **Answering** runs for every question.

```mermaid
flowchart LR
    V[10 lecture videos] -->|ffmpeg| A[mp3, 16 kHz mono]
    A -->|Whisper large-v2, Hindi to English| S[4,209 timed segments]
    S -->|merge_chunks.py| C[336 chunks of ~30 s]
    C -->|bge-m3 via Ollama| E[(embeddings_merged.joblib)]
    Q[Question] -->|bge-m3| QE[Question embedding]
    QE -->|cosine similarity| T[Top 5 chunks]
    E --> T
    T -->|prompt with timestamps| L[Llama 3.2 via Ollama]
    L --> R[Answer + tutorial + timestamp]
```

1. **Video to audio** (`video_to_mp3.py`): ffmpeg keeps only the sound, as 16 kHz mono mp3, which is what Whisper uses anyway.
2. **Speech to text** (`transcribe_colab.ipynb`): Whisper large-v2 on a free Google Colab T4 GPU transcribes and translates the Hindi speech into English segments, each with a start and end time. All 10 videos took 34 minutes.
3. **Chunking** (`merge_chunks.py`): Whisper's segments are only 1.5 to 7.5 seconds long on average. They are merged into chunks of about 30 seconds, so each chunk holds a whole idea.
4. **Embeddings** (`create_embeddings.py`): bge-m3 turns each chunk into 1,024 numbers that describe its meaning. The chunks, their timestamps and their embeddings are saved in a pandas DataFrame with joblib.
5. **Answering** (`process_incoming.py`):
   - The question is embedded with the same model.
   - The 5 most similar chunks are found with cosine similarity.
   - They are written into a prompt with their tutorial numbers and `m:ss` timestamps.
   - Llama 3.2 answers using only those chunks. The last prompt is saved to `prompt.txt` for inspection.

## Results: why chunk size matters

The same questions, searched over Whisper's raw segments and over the merged 30-second chunks:

| Question | Raw segments (4,209) | Merged chunks (336) |
|---|---|---|
| How do I make a form in HTML? | Tutorial 5, 9:04: *"In HTML, this is done"* (no answer) | **Tutorial 7, 2:41**: *"So this is the form, HTML form tag..."* |
| Inline vs block elements? | Tutorial 8, 10:19: the closing line that only repeats the question | **Tutorial 8, 0:00**: *"Inline elements are those which take only the required width..."* |
| How do I add an image? | Tutorial 10, 13:32: *"Create a website"* | 3rd result **Tutorial 5, 2:33**: *"Now there is an IMG tag in HTML..."* |

Merging also shrank the saved index from 39 MB to 3.3 MB, and cut embedding time from about 16 minutes to about 2.

## Problems solved along the way

- **A 2 GB laptop GPU can't run Whisper large.** The transcription moved to Google Colab's free T4 GPU, where it took 34 minutes instead of an estimated 10+ hours.
- **Random `400 Bad Request` errors from Ollama.** Printing Ollama's own error message showed that its internal worker sometimes refused connections when one request carried hundreds of texts. Sending batches of 64 texts fixed it: 0 failures over 4,209 embeddings.
- **Useless 2-second search results.** Merging segments into ~30-second chunks fixed retrieval (see the table above).

## Tech stack

Python 3.12 · ffmpeg · OpenAI Whisper (large-v2, on Google Colab) · Ollama · bge-m3 (1,024-dimensional embeddings) · Llama 3.2 (3B) · pandas · NumPy · scikit-learn · joblib · requests

## Project structure

| File | What it does |
|---|---|
| `video_to_mp3.py` | Converts every video in `videos/` to a 16 kHz mono mp3 in `audios/` |
| `transcribe_colab.ipynb` | Runs Whisper on Google Colab and produces one JSON file of timed segments per video |
| `merge_chunks.py` | Merges the segments in `jsons/` into ~30-second chunks in `merged_jsons/` |
| `create_embeddings.py` | Embeds every chunk with bge-m3 (in batches of 64) and saves `embeddings_merged.joblib` |
| `process_incoming.py` | Asks for questions, retrieves the top 5 chunks, builds the prompt and prints Llama 3.2's answer |

The videos, audio, transcripts and embeddings are **not** in this repository. The course content belongs to CodeWithHarry, and everything can be regenerated with the steps below.

## Run it yourself

You need Python 3.10+, [ffmpeg](https://ffmpeg.org/), [Ollama](https://ollama.com/) and a Google account for Colab.

```bash
git clone https://github.com/Div-yanshi/rag-teaching-assistant.git
cd rag-teaching-assistant
python -m venv .venv
.venv\Scripts\activate            # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
ollama pull bge-m3
ollama pull llama3.2
```

1. Put your lecture videos in a `videos/` folder, named like `Course name - Tutorial #1.mp4`. Use videos you have the right to use.
2. Run `python video_to_mp3.py`.
3. Open `transcribe_colab.ipynb` in Google Colab.
   - Choose a T4 GPU and upload the mp3 files from `audios/`.
   - Run all cells and download `jsons.zip`.
   - Unzip it into the project folder, so you get `jsons/1.json`, `jsons/2.json` and so on.
4. Run `python merge_chunks.py`.
5. Run `python create_embeddings.py`. Ollama must be running.
6. Run `python process_incoming.py` and ask questions.

## Limitations and next steps

- Answers take 45-70 seconds on a laptop CPU. A hosted LLM API would answer in a few seconds.
- Llama 3.2 (3B) is small and sometimes makes small mistakes. A larger model or a stricter prompt would help.
- There is no evaluation set yet. Next: 20 test questions with the expected tutorial and time, measuring hit rate@5 for every change.
- Planned:
  - a Streamlit web page
  - the real video titles, with clickable YouTube links that jump to the timestamp
  - overlapping chunks and hybrid (keyword + embedding) search
  - a vector database

## Credits

The project idea comes from Project 3 of CodeWithHarry's *Ultimate Job Ready Data Science Course*. The lecture videos are from CodeWithHarry's *Sigma Web Development* course. On top of that idea, this project adds:

- merging segments into 30-second chunks
- batched embedding requests
- a grounded prompt that returns timestamps in `m:ss` form
