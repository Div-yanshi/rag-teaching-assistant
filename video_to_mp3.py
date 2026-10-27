# Converts every video in videos/ to an mp3 in audios/, named by tutorial number
import os
import subprocess

for file in os.listdir("videos"):
    # "Sigma Web Development Course - Tutorial #7.mp4" -> "7"
    number = file.split("#")[1].split(".")[0]
    print("Converting tutorial", number)
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", f"videos/{file}",
        "-vn",                         # drop the picture, keep only the sound
        "-ac", "1", "-ar", "16000",    # mono, 16 kHz: what Whisper listens to anyway
        "-b:a", "32k",                 # small files, quick to upload in Step 5
        f"audios/{number}.mp3",
    ], check=True)