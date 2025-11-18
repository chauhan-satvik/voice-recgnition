import os
import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy.io.wavfile import write
from transformers import AutoFeatureExtractor, WavLMForXVector
from numpy.linalg import norm
import torch
from datetime import datetime
# ============================
# CONFIG
# ============================
DATA_DIR = "voice_db"
LOG_DIR = "logs"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

LOG_FILE = os.path.join(LOG_DIR, "recognition.log")

feature_extractor = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
model = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv")


# ============================
# LOGGING SYSTEM
# ============================
def log(message):
    timestamp = datetime.now().strftime("[%Y-%m-%d %H:%M:%S]")
    line = f"{timestamp} {message}\n"
    print(line.strip())
    with open(LOG_FILE, "a") as f:
        f.write(line)


# ============================
# RECORD AUDIO
# ============================
def record_audio(filename, duration=5):
    fs = 16000
    print(f"\n🎤 Recording for {duration}s...")
    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1)
    sd.wait()

    audio = audio.astype(np.float32)
    audio = audio / max(np.max(np.abs(audio)), 1e-8)

    write(filename, fs, audio)
    print(f"✔️ Saved: {filename}")

    return audio.flatten()
    

# ============================
# RMS ENERGY (for weighting)
# ============================
def calculate_weight(audio):
    # First 500 samples used as rough noise estimate
    noise = audio[:500]

    noise_power = np.mean(noise**2) + 1e-6
    signal_power = np.mean(audio**2)

    snr = signal_power / noise_power
    return snr


# ============================
# GET EMBEDDING
# ============================
def get_embedding(path):
    audio, sr = sf.read(path)
    if sr != 16000:
        raise ValueError("Audio must be 16kHz.")

    inputs = feature_extractor(audio, sampling_rate=sr, return_tensors="pt")

    with torch.no_grad():
        emb = model(**inputs).embeddings

    emb = emb.squeeze().numpy()
    emb = emb / np.linalg.norm(emb)  # Normalize embedding vector
    return emb



# ============================
# COSINE SIMILARITY
# ============================
def cosine_similarity(a, b):
    return np.dot(a, b) / (norm(a) * norm(b))


# ============================
# REGISTER PERSON (ADD SAMPLE)
# ============================
def register_person(name):
    person_dir = f"{DATA_DIR}/{name}"
    os.makedirs(person_dir, exist_ok=True)

    sample_idx = len([f for f in os.listdir(person_dir) if f.startswith("sample")]) + 1

    audio_path = f"{person_dir}/sample{sample_idx}.wav"
    emb_path = f"{person_dir}/emb{sample_idx}.npy"
    weight_path = f"{person_dir}/weight{sample_idx}.npy"

    audio = record_audio(audio_path)
    emb = get_embedding(audio_path)
    weight = calculate_weight(audio)

    np.save(emb_path, emb)
    np.save(weight_path, weight)

    log(f"[INFO] Added sample #{sample_idx} for {name} (weight={weight:.3f})")

    compute_master_embedding(name)

    # print("MIN:", np.min(audio), "MAX:", np.max(audio))
    # print("FIRST 10 SAMPLES:", audio[:10])


# ============================
# CALCULATE MASTER EMBEDDING (WEIGHTED)
# ============================
def compute_master_embedding(name):
    person_dir = f"{DATA_DIR}/{name}"

    embeddings = []
    weights = []

    for file in os.listdir(person_dir):
        if file.startswith("emb") and file.endswith(".npy"):
            idx = file.replace("emb", "").replace(".npy", "")
            emb = np.load(f"{person_dir}/emb{idx}.npy")
            weight = np.load(f"{person_dir}/weight{idx}.npy")

            embeddings.append(emb)
            weights.append(weight)

    if len(embeddings) == 0:
        log("[ERROR] No embeddings found!")
        return

    weights = np.array(weights)
    weights = weights / weights.sum()

    master_emb = np.zeros_like(embeddings[0])
    for emb, w in zip(embeddings, weights):
        master_emb += emb * w

    np.save(f"{person_dir}/master_embedding.npy", master_emb)

    log(f"[INFO] Master embedding recalculated for {name} using {len(embeddings)} samples.")


# ============================
# IDENTIFY PERSON
# ============================
def identify_person():
    test_audio_path = "test.wav"
    record_audio(test_audio_path)

    test_emb = get_embedding(test_audio_path)

    best_person = None
    best_score = -1

    for person in os.listdir(DATA_DIR):
        master_path = f"{DATA_DIR}/{person}/master_embedding.npy"
        if not os.path.exists(master_path):
            continue

        ref_emb = np.load(master_path)
        score = cosine_similarity(test_emb, ref_emb)

        log(f"[CHECK] {person} similarity={score:.3f}")

        if score > best_score:
            best_score = score
            best_person = person

    threshold = 0.80

    print("\n🔍 RESULT:")
    if best_score > threshold:
        print(f"✅ Match: {best_person} (score={best_score:.3f})")
        log(f"[RESULT] Match: {best_person} (score={best_score:.3f})")
    else:
        print("❌ Unknown person")
        log(f"[RESULT] Unknown person (score={best_score:.3f})")

    os.remove(test_audio_path)


# ============================
# MENU
# ============================
def main():
    while True:
        print("\n==============================")
        print("   ADVANCED VOICE RECOGNITION ")
        print("==============================")
        print("1. Add sample for person")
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