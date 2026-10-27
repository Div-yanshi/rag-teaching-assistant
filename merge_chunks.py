# Step 7b: merge Whisper's short chunks into ~30-second chunks, so each one holds a whole idea
import json
import os

TARGET_SECONDS = 30

os.makedirs("merged_jsons", exist_ok=True)

for json_file in os.listdir("jsons"):
    with open(f"jsons/{json_file}", encoding="utf-8") as f:
        content = json.load(f)

    # Collect chunks into groups that each cover about 30 seconds
    groups = []
    group = []
    for chunk in content["chunks"]:
        group.append(chunk)
        if group[-1]["end"] - group[0]["start"] >= TARGET_SECONDS:
            groups.append(group)
            group = []
    if group:  # whatever is left at the end of the video
        groups.append(group)

    # Each group becomes one chunk: from its first start to its last end, all texts joined
    new_chunks = [
        {"number": g[0]["number"], "title": g[0]["title"],
         "start": g[0]["start"], "end": g[-1]["end"],
         "text": " ".join(c["text"].strip() for c in g)}
        for g in groups
    ]
    with open(f"merged_jsons/{json_file}", "w", encoding="utf-8") as f:
        json.dump({"chunks": new_chunks, "text": content["text"]}, f)
    print(f"{json_file}: {len(content['chunks'])} chunks -> {len(new_chunks)}")