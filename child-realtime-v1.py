# integrated_child_hotword_realtime.py
# Required: transformers, torch, sounddevice, soundfile, numpy, speech_recognition, pyttsx3, requests
# Also your WavLM speaker model files will be downloaded automatically on first run.
# Put PERPLEXITY_API_KEY in your environment (.env or system env).

import os
import time
import queue
import threading
import json
import requests
from datetime import datetime

import numpy as np
import sounddevice as sd
import soundfile as sf
import torch
from numpy.linalg import norm

import speech_recognition as sr
import pyttsx3
from transformers import AutoFeatureExtractor, WavLMForXVector
from dotenv import load_dotenv
# -------------------------
# CONFIG (tune these)
# -------------------------
HOTWORD = "hey child"                        # lowercase
SAMPLE_RATE = 16000
WINDOW_SECONDS = 1.8                         # recognition window for WavLM
HOP_SECONDS = 0.5
CHUNK_SECONDS = 0.20
START_ENERGY = 0.008
CONFIDENCE_THRESHOLD = 0.72
REQUIRED_HITS = 1
MAX_BUFFER_SECONDS = 4.0
SPEAKER_TIMEOUT = 6.0                        # seconds to wait for speaker-ID before giving up
TRANSCRIPT_CHUNK_TIMEOUT = 8.0               # how long to keep transcribing while waiting for speaker-id
PERPLEXITY_TIMEOUT = 10                      # HTTP timeout in seconds for Perplexity API calls

DATA_DIR = "voice_db"
MEMORY_DIR = "memory"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MEMORY_DIR, exist_ok=True)

# Perplexity API key
load_dotenv()
PERPLEXITY_API_KEY = os.getenv("PERPLEXITY_API_KEY")  # ensure set

# -------------------------
# Load model & feature extractor (WavLM)
# -------------------------
print("Loading model (may take a while first run)...")
feature_extractor = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
model = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv")
model.eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
print("Model loaded on", device)

# -------------------------
# Utils: logging, speak, perplexity
# -------------------------
def log(msg):
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}")

engine_lock = threading.Lock()
def speak(text):
    """Speak and print reply (pyttsx3)."""
    log("CHILD: " + text)
    with engine_lock:
        engine = pyttsx3.init()
        voices = engine.getProperty('voices')
        engine.setProperty('voice', voices[1].id)
        engine.setProperty('rate', 170)
        engine.say(text)
        engine.runAndWait()
        engine.stop()

def ask_perplexity(prompt, memory_text=None):
    """Send prompt to Perplexity API and return text reply."""
    if PERPLEXITY_API_KEY is None:
        log("Perplexity API key not found in environment.")
        return "I can't reach my brain, API key missing."

    try:
        headers = {
            "Authorization": f"Bearer {PERPLEXITY_API_KEY}",
            "Content-Type": "application/json",
        }

        combined_prompt = ""
        if memory_text:
            combined_prompt += f"Memory: {memory_text}\n\n"

        combined_prompt += (
            "Respond as CHILD (Cognitive Highly-configurable Integrated Learning Device), "
            "AI humanoid assistant, who replies just like human keeping the conversation real and little sarcastic. Keep replies short, Gen-Z, natural, friendly, and conversational like a human. Don't explain too much. "
            f"User said: {prompt}"
        )

        payload = {
            "model": "sonar-pro",
            "messages": [
                {"role": "user", "content": combined_prompt}
            ]
        }

        r = requests.post("https://api.perplexity.ai/chat/completions", headers=headers, json=payload, timeout=PERPLEXITY_TIMEOUT)
        r.raise_for_status()
        data = r.json()
        return data["choices"][0]["message"]["content"]

    except Exception as e:
        log(f"Perplexity error: {e}")
        return "Sorry, my brain's offline right now."

# -------------------------
# Speaker master embeddings loader
# -------------------------
def load_masters(data_dir=DATA_DIR):
    masters = {}
    for person in os.listdir(data_dir):
        master_path = os.path.join(data_dir, person, "master_embedding.npy")
        if os.path.exists(master_path):
            emb = np.load(master_path)
            emb = emb / (np.linalg.norm(emb) + 1e-12)
            masters[person] = emb
    log(f"Loaded {len(masters)} master embeddings")
    return masters

# initial load
masters = load_masters()

# -------------------------
# Real-time speaker recognizer (runs in separate thread)
# Uses sounddevice streaming and WavLM embedding extraction
# -------------------------
audio_q = queue.Queue()

def sd_callback(indata, frames, time_info, status):
    if status:
        pass
    audio_q.put(indata.copy())

def cosine_similarity(a, b):
    return float(np.dot(a, b) / ((norm(a) * norm(b)) + 1e-12))

def estimate_snr(wave):
    wave = wave.astype(np.float32)
    if len(wave) < 500:
        return 0.0
    noise = wave[:500]
    noise_power = np.mean(noise**2) + 1e-9
    signal_power = np.mean(wave**2) + 1e-9
    return float(signal_power / noise_power)

def embedding_from_audio(wave, sr=SAMPLE_RATE):
    inputs = feature_extractor(wave, sampling_rate=sr, return_tensors="pt")
    with torch.no_grad():
        inputs = {k: v.to(device) for k, v in inputs.items()}
        out = model(**inputs).embeddings
        emb = out.squeeze().cpu().numpy()
    emb = emb / (np.linalg.norm(emb) + 1e-12)
    return emb

def recognize_speaker_background(result_queue, stop_event, window_seconds=WINDOW_SECONDS,
                                 hop_seconds=HOP_SECONDS, chunk_seconds=CHUNK_SECONDS,
                                 start_energy=START_ENERGY, snr_skip=0.5):
    """
    Stream audio from default input and try to recognize speaker.
    Writes (person, score) into result_queue once found or (None, None) on timeout/stop.
    """
    buffer = np.zeros((0,), dtype=np.float32)
    window_samples = int(window_seconds * SAMPLE_RATE)
    hop_samples = int(hop_seconds * SAMPLE_RATE)
    max_buffer = int(MAX_BUFFER_SECONDS * SAMPLE_RATE)
    consecutive_hits = 0
    last_eval_time = time.time()
    try:
        with sd.InputStream(channels=1, samplerate=SAMPLE_RATE, callback=sd_callback, blocksize=int(chunk_seconds * SAMPLE_RATE)):
            while not stop_event.is_set():
                # pull queued audio
                try:
                    chunk = audio_q.get(timeout=0.1)
                except queue.Empty:
                    chunk = None
                if chunk is not None:
                    samples = chunk.flatten().astype(np.float32)
                    buffer = np.concatenate((buffer, samples))
                    if buffer.shape[0] > max_buffer:
                        buffer = buffer[-max_buffer:]
                # skip if not enough energy
                if buffer.size == 0:
                    continue
                recent = buffer[-int(chunk_seconds * SAMPLE_RATE):]
                energy = np.sqrt(np.mean(recent**2))
                if energy < start_energy:
                    consecutive_hits = 0
                    continue
                # only evaluate when enough samples
                if buffer.shape[0] >= window_samples and (time.time() - last_eval_time) >= hop_seconds:
                    last_eval_time = time.time()
                    window_audio = buffer[-window_samples:]
                    snr_val = estimate_snr(window_audio)
                    if snr_val < snr_skip:
                        consecutive_hits = 0
                        # remove some older samples to avoid stuckness
                        buffer = buffer[-(window_samples//2):]
                        continue
                    emb = embedding_from_audio(window_audio, sr=SAMPLE_RATE)
                    # compare with loaded masters
                    best_person, best_score = None, -1.0
                    for person, master_emb in masters.items():
                        score = cosine_similarity(emb, master_emb)
                        if score > best_score:
                            best_score = score
                            best_person = person
                    log(f"[speaker-eval] best={best_person} score={best_score:.3f} snr={snr_val:.2f}")
                    if best_score >= CONFIDENCE_THRESHOLD:
                        consecutive_hits += 1
                    else:
                        consecutive_hits = 0
                    if consecutive_hits >= REQUIRED_HITS:
                        result_queue.put((best_person, float(best_score)))
                        return
                    # slide window slightly
                    if buffer.shape[0] > hop_samples:
                        buffer = buffer[-window_samples:]
                # small sleep
                time.sleep(0.005)
    except Exception as e:
        log(f"Recognizer error: {e}")
    # if stop_event ended or timeout, report nothing
    result_queue.put((None, None))
    return

# -------------------------
# Hotword watcher + orchestrator
# We'll use speech_recognition to detect the hotword in short utterances.
# When hotword found we:
#  - start speaker recognizer thread (background)
#  - start buffering subsequent transcriptions via speech_recognition
#  - wait until speaker recognizer returns (or times out)
#  - assemble user memory, call Perplexity and speak reply
# -------------------------
recognizer = sr.Recognizer()
mic = sr.Microphone()

def load_memory_for_user(user):
    path = os.path.join(MEMORY_DIR, f"{user}.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f).get("memory", "")
    else:
        # create empty
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"memory": ""}, f)
        return ""

def append_to_memory(user, new_text):
    path = os.path.join(MEMORY_DIR, f"{user}.json")
    mem = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            mem = json.load(f)
    if "memory" not in mem:
        mem["memory"] = ""
    # keep memory reasonably sized
    mem["memory"] += ("\n" + new_text)
    # truncate if huge
    if len(mem["memory"]) > 5000:
        mem["memory"] = mem["memory"][-5000:]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(mem, f)

def hotword_loop():
    """
    Main loop that waits for hotword and orchestrates recognition and chat.
    """
    global masters
    log("Adjusting for ambient noise...")
    with mic as source:
        recognizer.adjust_for_ambient_noise(source, duration=1.0)
    log("CHILD ready. Say the hotword: 'Hey CHILD'")

    while True:
        try:
            with mic as source:
                # listen short phrase to detect hotword
                log("Listening for hotword...")
                audio = recognizer.listen(source, timeout=None, phrase_time_limit=4)  # short window
                try:
                    text = recognizer.recognize_google(audio)
                    log("Heard (hotword check): " + text)
                except sr.UnknownValueError:
                    continue
                except Exception as e:
                    log(f"ASR error during hotword check: {e}")
                    continue

                if HOTWORD in text.lower():
                    log("Hotword detected! Starting speaker-ID + buffering transcript.")
                    # prepare shared objects
                    result_queue = queue.Queue()
                    stop_event = threading.Event()
                    # reload masters to pick up any new enrollments
                    masters = load_masters(DATA_DIR)
                    # start speaker recognition thread
                    recog_thread = threading.Thread(target=recognize_speaker_background, args=(result_queue, stop_event))
                    recog_thread.daemon = True
                    recog_thread.start()

                    # start buffering transcripts while speaker-id runs
                    buffered_texts = []
                    start_time = time.time()
                    while True:
                        # try to transcribe short utterances in background
                        with mic as source2:
                            try:
                                # shorter phrase_time_limit to stream quickly
                                audio_chunk = recognizer.listen(source2, timeout=TRANSCRIPT_CHUNK_TIMEOUT, phrase_time_limit=6)
                                try:
                                    chunk_text = recognizer.recognize_google(audio_chunk)
                                    log("Buffered speech: " + chunk_text)
                                    buffered_texts.append(chunk_text)
                                except sr.UnknownValueError:
                                    log("Unintelligible chunk while buffering.")
                                except Exception as e:
                                    log(f"ASR error while buffering: {e}")
                            except sr.WaitTimeoutError:
                                log("No speech while buffering (timeout chunk).")
                        # check if speaker thread produced result
                        try:
                            person, score = result_queue.get_nowait()
                            # got identity (might be None)
                            log(f"Speaker-ID returned: {person} score={score}")
                            stop_event.set()
                            break
                        except queue.Empty:
                            person, score = None, None
                        # timeout total waiting
                        if (time.time() - start_time) > SPEAKER_TIMEOUT:
                            log("Speaker recognition timeout. Proceeding with unknown identity.")
                            stop_event.set()
                            person, score = None, None
                            break
                    # join the thread gracefully
                    recog_thread.join(timeout=1.0)

                    # assemble buffered transcript into single prompt
                    if len(buffered_texts) == 0:
                        buffered_text = ""
                    else:
                        buffered_text = " ".join(buffered_texts)

                    log(f"Final buffered transcript: {buffered_text}")

                    # decide memory to use
                    memory_text = None
                    if person is not None:
                        # recognized a person
                        memory_text = load_memory_for_user(person)
                        # attach the buffered transcript to that user's memory after reply
                    else:
                        memory_text = ""  # generic

                    # call Perplexity with user memory + buffered transcript
                    if buffered_text.strip() == "":
                        # nothing to ask: just greet or say status
                        if person:
                            speak(f"Hi {person}, I'm ready.")
                        else:
                            speak("Who is this? I didn't catch that.")
                        continue

                    # ask Perplexity
                    reply = ask_perplexity(buffered_text, memory_text)
                    speak(reply)

                    # optionally append the buffered transcript to memory if recognized
                    if person:
                        append_to_memory(person, buffered_text)
                    # optionally add the assistant's reply to memory as well
                    # append_to_memory(person if person else "guest", "CHILD: " + reply)

                    # continue to listening for hotword again
                else:
                    # no hotword - you could also support direct chat w/out hotword
                    log("Hotword not present. Ignoring.")
                    continue

        except KeyboardInterrupt:
            log("Shutting down (keyboard interrupt).")
            break
        except Exception as e:
            log(f"Fatal error in hotword loop: {e}")
            time.sleep(1)

if __name__ == "__main__":
    hotword_loop()
