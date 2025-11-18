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

feature_extractor = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
model = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv")


# ============================
# RECORD AUDIO
# ============================
def record_audio(filename, duration=6):
    fs = 16000
    print(f"\n🎤 Recording for {duration}s...")
    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1)
    sd.wait()

    # Normalize audio volume
    audio = audio.astype(np.float32)
    audio = audio / max(np.max(np.abs(audio)), 1e-8)

    write(filename, fs, audio)
    print(f"✔️ Saved: {filename}")


# ============================
# GENERATE EMBEDDING
# ============================
def get_embedding(path):
    audio, sr = sf.read(path)

    if sr != 16000:
        raise ValueError("Audio must be 16kHz.")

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

    sample_index = len([f for f in os.listdir(person_dir) if f.startswith("sample")]) + 1
    audio_file = f"{person_dir}/sample{sample_index}.wav"
    emb_file = f"{person_dir}/emb{sample_index}.npy"

    record_audio(audio_file)
    emb = get_embedding(audio_file)

    np.save(emb_file, emb)
    print(f"🔐 Added sample #{sample_index} for {name}")

    compute_master_embedding(name)


# ============================
# MASTER EMBEDDING CALCULATION
# ============================
def compute_master_embedding(name):
    person_dir = f"{DATA_DIR}/{name}"

    embeddings = []
    for file in os.listdir(person_dir):
        if file.endswith(".npy") and file.startswith("emb"):
            emb = np.load(f"{person_dir}/{file}")
            embeddings.append(emb)

    if len(embeddings) == 0:
        print("❌ No embeddings found!")
        return

    mean_emb = np.mean(embeddings, axis=0)
    np.save(f"{person_dir}/master_embedding.npy", mean_emb)

    print(f"⭐ Updated master embedding for {name}\n")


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
        master_path = f"{DATA_DIR}/{person}/master_embedding.npy"
        if not os.path.exists(master_path):
            continue
        
        ref_emb = np.load(master_path)
        score = cosine_similarity(test_emb, ref_emb)

        print(f"🧪 {person} similarity: {score:.3f}")

        if score > best_score:
            best_score = score
            best_person = person

    print("\n🔍 RESULT:")

    # Dynamic thresholding
    threshold = 0.70  

    if best_score > threshold:
        print(f"✅ Voice matches: {best_person} (score: {best_score:.3f})")
    else:
        print("❌ Unknown person")

    os.remove(test_audio)


# ============================
# MENU SYSTEM
# ============================
def main():
    while True:
        print("\n==============================")
        print(" CHILD's VOICE RECOGNITION ")
        print("==============================")
        print("1. Register/Add sample to person")
        print("2. Recalculate master embedding")
        print("3. Identify person")
        print("4. Exit\n")

        choice = input("Choose: ").strip()

        if choice == "1":
            name = input("Enter person's name: ")
            register_person(name)

        elif choice == "2":
            name = input("Enter person's name: ")
            compute_master_embedding(name)

        elif choice == "3":
            identify_person()

        elif choice == "4":
            break

        else:
            print("Invalid choice.")

if __name__ == "__main__":
    main()