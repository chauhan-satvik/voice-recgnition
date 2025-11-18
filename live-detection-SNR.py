import os
import time
import queue
import threading
import numpy as np
import sounddevice as sd
import soundfile as sf
import torch
from numpy.linalg import norm
from transformers import AutoFeatureExtractor, WavLMForXVector

# CONFIG (tune these)
SAMPLE_RATE = 16000
WINDOW_SECONDS = 1.6  # length of audio used to compute embedding (trade-off latency vs accuracy)
HOP_SECONDS = 0.5           # how often we evaluate (CPU cost)
CHUNK_SECONDS = 0.25       # how much audio we read per callback
START_ENERGY = 0.008        # minimal RMS to consider user started speaking
CONFIDENCE_THRESHOLD = 0.78 # similarity threshold (tune on your data)
REQUIRED_HITS = 1         # consecutive positive windows before final decision
MAX_BUFFER_SECONDS = 4.0    # maximum rolling buffer to keep (avoid runaway)

DATA_DIR = "voice_db"

# Load model/feature extractor (use existing)
feature_extractor = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
model = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv")
model.eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# load master embeddings into memory (normalized)
def load_masters(data_dir=DATA_DIR):
    masters = {}
    for person in os.listdir(data_dir):
        master_path = os.path.join(data_dir, person, "master_embedding.npy")
        if os.path.exists(master_path):
            emb = np.load(master_path)
            # ensure normalized
            emb = emb / (np.linalg.norm(emb) + 1e-12)
            masters[person] = emb
    return masters

masters = load_masters()

# cosine similarity
def cosine_similarity(a, b):
    return float(np.dot(a, b) / ((norm(a) * norm(b)) + 1e-12))

# simple SNR estimate for a window (not used as weight for recognition here, but could be used to skip bad windows)
def estimate_snr(wave):
    wave = wave.astype(np.float32)
    if len(wave) < 500:
        return 0.0
    noise = wave[:500]
    noise_power = np.mean(noise**2) + 1e-9
    signal_power = np.mean(wave**2) + 1e-9
    return float(signal_power / noise_power)

# extract embedding from a numpy float32 array (mono) -> normalized numpy vector
def embedding_from_audio(wave, sr=SAMPLE_RATE):
    inputs = feature_extractor(wave, sampling_rate=sr, return_tensors="pt")
    with torch.no_grad():
        inputs = {k: v.to(device) for k, v in inputs.items()}
        out = model(**inputs).embeddings
        emb = out.squeeze().cpu().numpy()
    emb = emb / (np.linalg.norm(emb) + 1e-12)
    return emb

# streaming buffer using a queue
audio_q = queue.Queue()

# callback for sounddevice, pushes raw frames to queue
def sd_callback(indata, frames, time_info, status):
    if status:
        # you can log status if you want
        pass
    # indata shape: (frames, channels)
    audio_q.put(indata.copy())

# main recognition thread
def recognize_realtime():
    buffer = np.zeros((0,), dtype=np.float32)
    hop_samples = int(HOP_SECONDS * SAMPLE_RATE)
    window_samples = int(WINDOW_SECONDS * SAMPLE_RATE)
    max_buffer_samples = int(MAX_BUFFER_SECONDS * SAMPLE_RATE)

    consecutive_hits = 0
    last_report_time = 0

    print("Listening... (press Ctrl+C to stop)")

    try:
        while True:
            # pull all queued chunks quickly
            try:
                chunk = audio_q.get(timeout=0.1)  # block small time
            except queue.Empty:
                chunk = None

            if chunk is not None:
                # flatten, ensure float32
                samples = chunk.flatten().astype(np.float32)
                buffer = np.concatenate((buffer, samples))
                # keep buffer bounded
                if buffer.shape[0] > max_buffer_samples:
                    buffer = buffer[-max_buffer_samples:]

            # compute RMS energy for start gating
            if buffer.size == 0:
                continue

            # compute energy of last chunk
            recent = buffer[-int(CHUNK_SECONDS * SAMPLE_RATE):]
            energy = np.sqrt(np.mean(recent**2))

            # if energy < START_ENERGY, skip heavy processing
            if energy < START_ENERGY:
                consecutive_hits = 0
                continue

            # we have speech activity, evaluate on last WINDOW_SECONDS of audio if enough
            if buffer.shape[0] >= window_samples:
                window_audio = buffer[-window_samples:]

                # optional: skip windows with terrible snr
                snr_val = estimate_snr(window_audio)
                if snr_val < 1:  # very noisy, skip
                    # you can lower this threshold if your mic is bad
                    # clear consecutive hits so we don't accumulate on noise
                    consecutive_hits = 0
                    # drop a bit of buffer to wait for better speech
                    buffer = buffer[-(window_samples//2):]
                    continue

                # compute embedding (this is the costly op)
                t0 = time.time()
                emb = embedding_from_audio(window_audio, sr=SAMPLE_RATE)
                t_model = time.time() - t0

                # compare with masters
                best_person = None
                best_score = -1.0
                for person, master_emb in masters.items():
                    score = cosine_similarity(emb, master_emb)
                    if score > best_score:
                        best_score = score
                        best_person = person

                print(f"[eval] best={best_person} score={best_score:.3f} snr={snr_val:.2f} model_time={t_model:.2f}s")

                # check threshold
                if best_score >= CONFIDENCE_THRESHOLD:
                    consecutive_hits += 1
                else:
                    consecutive_hits = 0

                if consecutive_hits >= REQUIRED_HITS:
                    # success — report and break (or keep listening depending on your app)
                    now = time.time()
                    print(f"✅ RECOGNIZED: {best_person} (score={best_score:.3f})")
                    # you can log or trigger action here
                    return best_person, best_score

                # hop forward: drop HOP_SECONDS worth of samples from buffer head to avoid re-evaluating same window
                if buffer.shape[0] > hop_samples:
                    buffer = buffer[-(window_samples):]  # keep last window samples (sliding)
                    # optional: advance by hop size by cropping older samples
                    # buffer = buffer[-(window_samples - hop_samples):]  # but simpler: keep window
            # tiny sleep to avoid busy-loop
            time.sleep(0.01)

    except KeyboardInterrupt:
        print("Stopped by user")
        return None, None

# runner
def run_listener():
    # (re)load masters in case updated
    global masters
    masters = load_masters()

    # sounddevice stream
    with sd.InputStream(channels=1, samplerate=SAMPLE_RATE, callback=sd_callback, blocksize=int(CHUNK_SECONDS * SAMPLE_RATE)):
        person, score = recognize_realtime()
        return person, score

if __name__ == "__main__":
    p, s = run_listener()
    print("Result:", p, s)
