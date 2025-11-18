import os
import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy.io.wavfile import write
from transformers import AutoFeatureExtractor, WavLMForXVector
from numpy.linalg import norm
import torch

# ============================
# CONFIG
# ============================
DATA_DIR = "voice_db"
os.makedirs(DATA_DIR, exist_ok=True)

# Load proper feature extractor (NOT tokenizer)
feature_extractor = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
model = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv")

# ============================
# RECORD AUDIO
# ============================
def record_audio(filename, duration=4):
    fs = 16000
    print(f"\n🎤 Recording for {duration}s...")
    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1)
    sd.wait()
    write(filename, fs, audio)
    print(f"✔️ Saved: {filename}")

# ============================
# GET EMBEDDING
# ============================
def get_embedding(path):
    audio, sr = sf.read(path)
    if sr != 16000:
        raise ValueError("Audio must be 16kHz.")

    # Use feature extractor (NO TOKENIZER)
    inputs = feature_extractor(audio, sampling_rate=sr, return_tensors="pt")

    with torch.no_grad():
        emb = model(**inputs).embeddings

    return emb.squeeze().numpy()

# ============================
# COSINE SIMILARITY
# ============================
def cosine_similarity(a, b):
    return np.dot(a, b) / (norm(a) * norm(b))

# ============================
# REGISTER PERSON
# ============================
def register_person(name):
    person_dir = f"{DATA_DIR}/{name}"
    os.makedirs(person_dir, exist_ok=True)

    audio_file = f"{person_dir}/sample.wav"
    emb_file = f"{person_dir}/embedding.npy"

    record_audio(audio_file)
    emb = get_embedding(audio_file)

    np.save(emb_file, emb)
    print(f"🔐 Registered voice for {name}\n")

# ============================
# IDENTIFY PERSON
# ============================
def identify_person():
    test_audio = "test.wav"
    record_audio(test_audio)

    test_emb = get_embedding(test_audio)

    best_person = None
    best_score = -1

    for person in os.listdir(DATA_DIR):
        emb_path = f"{DATA_DIR}/{person}/embedding.npy"
        ref_emb = np.load(emb_path)

        score = cosine_similarity(test_emb, ref_emb)
        print(f"🧪 {person} similarity: {score:.3f}")

        if score > best_score:
            best_score = score
            best_person = person

    print("\n🔍 RESULT:")
    if best_score > 0.75:
        print(f"✅ Voice matches: {best_person}")
    else:
        print("❌ Unknown person")

    os.remove(test_audio)

# ============================
# MENU
# ============================
def main():
    while True:
        print("\n==============================")
        print("   WAVLM SPEAKER RECOGNITION  ")
        print("==============================")
        print("1. Register new person")
        print("2. Identify person")
        print("3. Exit\n")

        choice = input("Choose: ").strip()

        if choice == "1":
            name = input("Enter person's name: ")
            register_person(name)

        elif choice == "2":
            identify_person()

        elif choice == "3":
            break

        else:
            print("Invalid choice.")

if __name__ == "__main__":
    main()