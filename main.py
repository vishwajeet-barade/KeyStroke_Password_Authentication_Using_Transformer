
import os
import io
import time
import json
import sqlite3
import hashlib
import threading
import tkinter as tk
import tkinter.simpledialog as simpledialog
from tkinter import messagebox, filedialog
import numpy as np
from numpy.linalg import norm
import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------
# CONFIG
# --------------------------
CHECKPOINT_PATH = "checkpoints/gui_model_clean.pth"
DB_PATH = "data/keystroke_v5.db"
MAX_LEN = 200
DEFAULT_THRESHOLD = 0.75
ENROLL_SAMPLES_REQUIRED = 5
SIM_STD_PENALTY = 0.2   # multiplier for std penalty in final embedding score
EPS = 1e-3

os.makedirs("data", exist_ok=True)

# --------------------------
# MODEL (same as v4)
# --------------------------
class TransformerEncoder(nn.Module):
    def __init__(self, d_model=64, nhead=4, num_layers=2, max_len=MAX_LEN):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model * max_len, 128)

    def forward(self, x):
        x = x.unsqueeze(-1)  # [B, L, 1]
        x = self.input_proj(x)
        x = self.transformer(x)
        x = x.flatten(1)
        x = self.fc(x)
        return F.normalize(x, p=2, dim=1)

# --------------------------
# UTILITIES
# --------------------------
def pad_vector(vec, max_len=MAX_LEN):
    vec = list(vec)[:max_len]
    if len(vec) < max_len:
        vec += [0.0] * (max_len - len(vec))
    return np.array(vec, dtype=np.float32)

def sample_normalize(sample_vec):
    mean = np.mean(sample_vec)
    std = np.std(sample_vec)
    if std < 1e-8:
        return sample_vec - mean
    return (sample_vec - mean) / std

def compute_feature_vector(dwell_times, flight_times, hold_ratio, inter_latency, upup_latency, overlap, max_len=MAX_LEN, normalize=False):
    composed = []
    L = max(len(dwell_times), len(flight_times), len(hold_ratio), len(inter_latency), len(upup_latency), len(overlap))
    for i in range(L):
        composed.append(dwell_times[i] if i < len(dwell_times) else 0.0)
        composed.append(flight_times[i] if i < len(flight_times) else 0.0)
        composed.append(hold_ratio[i] if i < len(hold_ratio) else 0.0)
        composed.append(inter_latency[i] if i < len(inter_latency) else 0.0)
        composed.append(upup_latency[i] if i < len(upup_latency) else 0.0)
        composed.append(overlap[i] if i < len(overlap) else 0.0)
    vec = pad_vector(composed, max_len)
    if normalize:
        vec = sample_normalize(vec)
    return vec

def compute_embedding_from_vector(encoder, vec_numpy):
    x = torch.tensor(vec_numpy, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        emb = encoder(x)
    return emb.squeeze(0).cpu().numpy()

def cosine_similarity(a, b):
    denom = (norm(a) * norm(b) + 1e-10)
    return float(np.dot(a, b) / denom)

# --------------------------
# DATABASE (SQLite) helpers
# --------------------------
def init_db(path=DB_PATH):
    """
    Create DB and required columns. If behavioral_template column is missing, add it.
    """
    conn = sqlite3.connect(path)
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY,
        username TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        templates BLOB,              -- embeddings blob (np.savez_compressed)
        behavioral_template BLOB     -- JSON bytes for dwell/flight averages and counts
    )
    """)
    # If DB existed previously without column, ensure column exists (best-effort)
    # This will succeed with no-op if column exists.
    try:
        cur.execute("SELECT behavioral_template FROM users LIMIT 1")
    except sqlite3.OperationalError:
        # Add column if missing
        try:
            cur.execute("ALTER TABLE users ADD COLUMN behavioral_template BLOB")
        except Exception:
            pass
    conn.commit()
    conn.close()

def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()

def save_templates_blob(np_array2d: np.ndarray) -> bytes:
    bio = io.BytesIO()
    np.savez_compressed(bio, data=np_array2d)
    return bio.getvalue()

def load_templates_from_blob(blob: bytes) -> np.ndarray:
    bio = io.BytesIO(blob)
    bio.seek(0)
    with np.load(bio) as data:
        arr = data["data"]
        return np.asarray(arr)

def save_behavioral_blob(template_dict: dict) -> bytes:
    # JSON safe floats
    return json.dumps(template_dict).encode("utf-8")

def load_behavioral_from_blob(blob: bytes) -> dict:
    if blob is None:
        return None
    try:
        return json.loads(blob.decode("utf-8"))
    except Exception:
        return None

def get_user_record(username: str):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT id, username, password_hash, templates, behavioral_template FROM users WHERE username = ?", (username,))
    row = cur.fetchone()
    conn.close()
    return row  # None or tuple

def create_user(username: str, password_hash: str, first_embedding: np.ndarray, behavioral_template: dict = None):
    blob = save_templates_blob(np.expand_dims(first_embedding, 0))
    bblob = save_behavioral_blob(behavioral_template) if behavioral_template is not None else None
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("INSERT INTO users (username, password_hash, templates, behavioral_template) VALUES (?, ?, ?, ?)", (username, password_hash, blob, bblob))
    conn.commit()
    conn.close()

def append_user_embedding(username: str, new_embedding: np.ndarray):
    rec = get_user_record(username)
    if rec is None:
        raise ValueError("User not found")
    blob = rec[3]
    if blob is None:
        arr = np.expand_dims(new_embedding, 0)
    else:
        arr = load_templates_from_blob(blob)
        arr = np.vstack([arr, np.expand_dims(new_embedding, 0)])
    new_blob = save_templates_blob(arr)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("UPDATE users SET templates = ? WHERE username = ?", (new_blob, username))
    conn.commit()
    conn.close()

def update_user_behavioral(username: str, new_template: dict):
    """
    Overwrites the behavioral_template column with new_template (JSON).
    Caller is responsible for merging previous templates if desired.
    """
    bblob = save_behavioral_blob(new_template) if new_template is not None else None
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("UPDATE users SET behavioral_template = ? WHERE username = ?", (bblob, username))
    conn.commit()
    conn.close()

def update_user_password(username: str, new_password_hash: str):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("UPDATE users SET password_hash = ? WHERE username = ?", (new_password_hash, username))
    conn.commit()
    conn.close()

# --------------------------
# Encoder loader
# --------------------------
def load_encoder(checkpoint_path=CHECKPOINT_PATH):
    encoder = TransformerEncoder()
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")
    # Use safe load if possible. If checkpoint is a state_dict or dict, handle.
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    try:
        if isinstance(checkpoint, dict) and "model_state" in checkpoint:
            encoder.load_state_dict(checkpoint["model_state"], strict=False)
        else:
            encoder.load_state_dict(checkpoint, strict=False)
    except Exception as e:
        print("Warning while loading checkpoint (non-strict):", e)
    encoder.eval()
    return encoder

# --------------------------
# Behavioral Scoring Helpers
# --------------------------
def aggregate_behavioral_samples(list_of_samples):
    """
    list_of_samples: each sample is dict: {"dwell": {key: [durations]}, "flight": {"k1->k2": [durations]}}
    Return template: {"dwell_avg": {...}, "dwell_std": {...}, "flight_avg": {...}, "flight_std": {...}, "n_samples": int}
    We average over values across samples (not occurrences) to produce per-key means.
    """
    dwell_vals = {}   # key -> list of all durations across samples
    flight_vals = {}  # digraph -> list of durations
    total_samples = 0
    for samp in list_of_samples:
        total_samples += 1
        d = samp.get("dwell", {})
        f = samp.get("flight", {})
        for k, lst in d.items():
            dwell_vals.setdefault(k, []).extend(lst if isinstance(lst, list) else [lst])
        for k, lst in f.items():
            flight_vals.setdefault(k, []).extend(lst if isinstance(lst, list) else [lst])
    dwell_avg = {k: float(np.mean(v)) for k, v in dwell_vals.items()} if dwell_vals else {}
    dwell_std = {k: float(np.std(v)) for k, v in dwell_vals.items()} if dwell_vals else {}
    flight_avg = {k: float(np.mean(v)) for k, v in flight_vals.items()} if flight_vals else {}
    flight_std = {k: float(np.std(v)) for k, v in flight_vals.items()} if flight_vals else {}
    return {"dwell_avg": dwell_avg, "dwell_std": dwell_std, "flight_avg": flight_avg, "flight_std": flight_std, "n_samples": total_samples}

def merge_behavioral_templates(old_tpl: dict, new_tpl: dict):
    """
    Merge two templates (old_tpl with count n_old, new_tpl with count n_new) into combined mean/std.
    For simplicity and robustness, we merge by collecting pseudo-sample lists:
      - Reconstruct per-key value lists using mean & std and counts (approximation), or prefer direct sum-of-values if stored.
    Simpler approach: if old_tpl contains raw aggregated lists we could use them; but since we store means/std,
    we'll perform weighted average of means assuming counts as weights.
    """
    if old_tpl is None:
        return new_tpl
    if new_tpl is None:
        return old_tpl
    n_old = int(old_tpl.get("n_samples", 1))
    n_new = int(new_tpl.get("n_samples", 1))
    merged = {"dwell_avg": {}, "dwell_std": {}, "flight_avg": {}, "flight_std": {}, "n_samples": n_old + n_new}
    # Merge dwell keys
    keys = set(list(old_tpl.get("dwell_avg", {}).keys()) + list(new_tpl.get("dwell_avg", {}).keys()))
    for k in keys:
        a = old_tpl.get("dwell_avg", {}).get(k)
        b = new_tpl.get("dwell_avg", {}).get(k)
        if a is None:
            merged["dwell_avg"][k] = b
            merged["dwell_std"][k] = new_tpl.get("dwell_std", {}).get(k, 0.0)
        elif b is None:
            merged["dwell_avg"][k] = a
            merged["dwell_std"][k] = old_tpl.get("dwell_std", {}).get(k, 0.0)
        else:
            # weighted mean
            merged["dwell_avg"][k] = float((a * n_old + b * n_new) / (n_old + n_new))
            # approximate std combine: sqrt( ( (std_a^2 + mean_a^2)*n_old + (std_b^2 + mean_b^2)*n_new )/(N) - merged_mean^2 )
            var_a = (old_tpl.get("dwell_std", {}).get(k, 0.0) ** 2)
            var_b = (new_tpl.get("dwell_std", {}).get(k, 0.0) ** 2)
            mean_sq = ( (var_a + a*a) * n_old + (var_b + b*b) * n_new ) / (n_old + n_new)
            merged_var = max(0.0, mean_sq - merged["dwell_avg"][k]**2)
            merged["dwell_std"][k] = float(np.sqrt(merged_var))
    # Merge flight keys (same logic)
    keys = set(list(old_tpl.get("flight_avg", {}).keys()) + list(new_tpl.get("flight_avg", {}).keys()))
    for k in keys:
        a = old_tpl.get("flight_avg", {}).get(k)
        b = new_tpl.get("flight_avg", {}).get(k)
        if a is None:
            merged["flight_avg"][k] = b
            merged["flight_std"][k] = new_tpl.get("flight_std", {}).get(k, 0.0)
        elif b is None:
            merged["flight_avg"][k] = a
            merged["flight_std"][k] = old_tpl.get("flight_std", {}).get(k, 0.0)
        else:
            merged["flight_avg"][k] = float((a * n_old + b * n_new) / (n_old + n_new))
            var_a = (old_tpl.get("flight_std", {}).get(k, 0.0) ** 2)
            var_b = (new_tpl.get("flight_std", {}).get(k, 0.0) ** 2)
            mean_sq = ( (var_a + a*a) * n_old + (var_b + b*b) * n_new ) / (n_old + n_new)
            merged_var = max(0.0, mean_sq - merged["flight_avg"][k]**2)
            merged["flight_std"][k] = float(np.sqrt(merged_var))
    return merged

def behavioral_similarity(template: dict, sample: dict, dwell_weight=0.6, flight_weight=0.4):
    """
    template: {"dwell_avg":{k:mean}, "flight_avg":{k:mean}, ...}
    sample: {"dwell": {k:[durations]}, "flight": {"k1->k2":[durations]}}
    returns: similarity in [0,1]
    """
    if template is None:
        return None
    # compute sample averages for keys present
    sample_dwell_avg = {k: float(np.mean(v)) for k, v in sample.get("dwell", {}).items() if len(v) > 0}
    sample_flight_avg = {k: float(np.mean(v)) for k, v in sample.get("flight", {}).items() if len(v) > 0}
    # dwell similarity
    dwell_scores = []
    for k, tpl_val in template.get("dwell_avg", {}).items():
        if k in sample_dwell_avg:
            samp = sample_dwell_avg[k]
            # similarity mapping: 1 - abs diff / max(tpl, eps), clamp [0,1]
            sim = 1.0 - min(1.0, abs(samp - tpl_val) / max(abs(tpl_val), EPS))
            dwell_scores.append(sim)
    flight_scores = []
    for k, tpl_val in template.get("flight_avg", {}).items():
        if k in sample_flight_avg:
            samp = sample_flight_avg[k]
            sim = 1.0 - min(1.0, abs(samp - tpl_val) / max(abs(tpl_val), EPS))
            flight_scores.append(sim)
    if len(dwell_scores) == 0 and len(flight_scores) == 0:
        # no overlapping keys/digraphs -> can't compute behavioral similarity
        return None
    dwell_sim = float(np.mean(dwell_scores)) if dwell_scores else 0.0
    flight_sim = float(np.mean(flight_scores)) if flight_scores else 0.0
    beh_sim = dwell_weight * dwell_sim + flight_weight * flight_sim
    return {"dwell_sim": dwell_sim, "flight_sim": flight_sim, "combined": beh_sim, "num_dwell": len(dwell_scores), "num_flight": len(flight_scores)}

# --------------------------
# GUI App
# --------------------------
class KeystrokeAdvancedGUI:
    def __init__(self, root):
        self.root = root
        root.title("Keystroke Advanced v5 — Behavioral + Embedding")
        root.geometry("900x760")

        init_db(DB_PATH)  # ensure DB exists

        self.encoder = None
        self._load_encoder_async()

        # keystroke capture structures
        self.keydown_times = {}    # index -> press_time
        self.keyup_times = {}      # index -> release_time
        self.key_order = []        # list of key identifiers in order ("a", "b", "Return", etc.)
        self.capturing = False

        # enrollment buffers
        self.enroll_buffer = {}  # username -> list of samples (each sample: (vec, pwd, beh_sample, emb))
        # beh_sample = {"dwell": {k:[durations]}, "flight": {k1->k2:[durations]}}

        # options
        self.threshold = tk.DoubleVar(value=DEFAULT_THRESHOLD)
        self.normalize_var = tk.BooleanVar(value=False)
        self.enroll_required = tk.IntVar(value=ENROLL_SAMPLES_REQUIRED)
        self.use_behavioral = tk.BooleanVar(value=True)
        self.weight_embedding = tk.DoubleVar(value=0.5)
        self.weight_behavioral = tk.DoubleVar(value=0.5)
        self.dwell_weight = tk.DoubleVar(value=0.6)
        self.flight_weight = tk.DoubleVar(value=0.4)

        self._make_widgets()
        self.log("App started. Loading encoder...")

    def _load_encoder_async(self):
        def target():
            try:
                self.encoder = load_encoder()
                self.log("✅ Encoder loaded.")
            except Exception as e:
                self.log(f"❌ Encoder load failed: {e}")
                # don't block app - encoder optional for behavioral-only mode
        t = threading.Thread(target=target, daemon=True)
        t.start()

    def _make_widgets(self):
        frm = tk.Frame(self.root); frm.pack(padx=8, pady=8, fill=tk.X)
        tk.Label(frm, text="Username:").grid(row=0, column=0, sticky="w")
        self.username_entry = tk.Entry(frm, width=30); self.username_entry.grid(row=0, column=1, padx=6, sticky="w")

        tk.Label(frm, text="Password Field (type here):").grid(row=1, column=0, sticky="w")
        self.password_entry = tk.Entry(frm, show="*", width=60); self.password_entry.grid(row=1, column=1, padx=6, sticky="w")
        # bind key events
        self.password_entry.bind("<KeyPress>", self.on_keydown)
        self.password_entry.bind("<KeyRelease>", self.on_keyup)
        self.password_entry.bind("<FocusIn>", self.on_focus_in)
        self.password_entry.bind("<FocusOut>", self.on_focus_out)

        btnf = tk.Frame(self.root); btnf.pack(pady=8)
        tk.Button(btnf, text="Enroll Sample", width=14, command=self.enroll_sample).grid(row=0, column=0, padx=6)
        tk.Button(btnf, text="Finish Enroll", width=14, command=self.finish_enroll).grid(row=0, column=1, padx=6)
        tk.Button(btnf, text="Login / Verify", width=14, command=self.verify_login).grid(row=0, column=2, padx=6)
        tk.Button(btnf, text="Identify", width=14, command=self.identify_current).grid(row=0, column=3, padx=6)
        tk.Button(btnf, text="Export DB", width=12, command=self.export_db).grid(row=0, column=4, padx=6)

        optf = tk.LabelFrame(self.root, text="Options"); optf.pack(fill=tk.X, padx=8, pady=6)
        tk.Checkbutton(optf, text="Normalize (z-score)", variable=self.normalize_var).grid(row=0, column=0, sticky="w", padx=6)
        tk.Checkbutton(optf, text="Use Behavioral Template", variable=self.use_behavioral).grid(row=0, column=1, sticky="w", padx=6)
        tk.Label(optf, text="Similarity Threshold:").grid(row=1, column=0, sticky="w", padx=6)
        tk.Scale(optf, from_=0, to=1, orient=tk.HORIZONTAL, resolution=0.01, length=300, variable=self.threshold).grid(row=2, column=0, padx=6)
        tk.Label(optf, text="Enroll samples required:").grid(row=0, column=2, sticky="w", padx=6)
        tk.Spinbox(optf, from_=1, to=20, textvariable=self.enroll_required, width=5).grid(row=0, column=3, padx=6, sticky="w")

        # weights for combining embedding & behavioral
        wframe = tk.LabelFrame(self.root, text="Scoring Weights"); wframe.pack(fill=tk.X, padx=8, pady=6)
        tk.Label(wframe, text="Embedding weight:").grid(row=0, column=0, sticky="w", padx=6)
        tk.Scale(wframe, from_=0, to=1, orient=tk.HORIZONTAL, resolution=0.01, length=220, variable=self.weight_embedding).grid(row=0, column=1, padx=6)
        tk.Label(wframe, text="Behavioral weight:").grid(row=0, column=2, sticky="w", padx=6)
        tk.Scale(wframe, from_=0, to=1, orient=tk.HORIZONTAL, resolution=0.01, length=220, variable=self.weight_behavioral).grid(row=0, column=3, padx=6)

        tk.Label(wframe, text="Behavioral breakdown (dwell vs flight):").grid(row=1, column=0, sticky="w", padx=6)
        tk.Scale(wframe, from_=0, to=1, orient=tk.HORIZONTAL, resolution=0.01, length=220, variable=self.dwell_weight).grid(row=1, column=1, padx=6)
        tk.Label(wframe, text="Flight weight (computed as 1-dwell):").grid(row=1, column=2, sticky="w", padx=6)
        tk.Scale(wframe, from_=0, to=1, orient=tk.HORIZONTAL, resolution=0.01, length=220, variable=self.flight_weight).grid(row=1, column=3, padx=6)

        # info log
        self.info = tk.Text(self.root, height=26, width=110, state=tk.DISABLED); self.info.pack(padx=8, pady=8)

    def log(self, text):
        self.info.config(state=tk.NORMAL)
        self.info.insert(tk.END, f"{time.strftime('%H:%M:%S')}  {text}\n")
        self.info.see(tk.END)
        self.info.config(state=tk.DISABLED)

    # -------------------------
    # Capture
    # -------------------------
    def on_focus_in(self, _):
        self.keydown_times.clear()
        self.keyup_times.clear()
        self.key_order.clear()
        self.capturing = True
        self.log("Started capturing keystrokes...")

    def on_focus_out(self, _):
        self.capturing = False
        self.log("Stopped capturing.")

    def on_keydown(self, event):
        if not self.capturing:
            return
        ts = time.time()
        kid = len(self.key_order)
        # determine a key identifier: prefer printable char, else keysym
        keyid = event.char if event.char and event.char.strip() != "" else event.keysym
        self.key_order.append(keyid)
        self.keydown_times[kid] = ts

    def on_keyup(self, event):
        if not self.capturing:
            return
        ts = time.time()
        # find first key index without keyup recorded
        for kid in range(len(self.key_order)):
            if kid not in self.keyup_times:
                self.keyup_times[kid] = ts
                break

    def get_all_features(self):
        """
        Return:
          dwell_list, flight_list, hold_ratio, inter_latency, upup_latency, overlap
        and also behavioral sample dict:
          {"dwell": {key:[durations]}, "flight": {"k1->k2":[durations]}}
        """
        n = len(self.key_order)
        if n == 0:
            return [], [], [], [], [], [], {"dwell": {}, "flight": {}}
        dwell, flight, hold_ratio, inter_latency, upup_latency, overlap = [], [], [], [], [], []
        beh_dwell = {}   # key -> [durations]
        beh_flight = {}  # 'k1->k2' -> [durations]
        for i in range(n):
            kd = self.keydown_times.get(i)
            ku = self.keyup_times.get(i)
            d = 0.0
            if kd is not None and ku is not None:
                d = max(0.0, ku - kd)
            dwell.append(d)
            # behavioral dwell logging
            keyid = self.key_order[i]
            beh_dwell.setdefault(keyid, []).append(d)
        for i in range(n - 1):
            kd_i = self.keydown_times.get(i)
            kd_j = self.keydown_times.get(i + 1)
            ku_i = self.keyup_times.get(i)
            ku_j = self.keyup_times.get(i + 1)
            # flight: next_keydown - prev_keyup
            flight_v = 0.0
            if kd_j is not None and ku_i is not None:
                flight_v = max(0.0, kd_j - ku_i)
            flight.append(flight_v)
            inter_latency.append(max(0.0, kd_j - kd_i) if (kd_i is not None and kd_j is not None) else 0.0)
            upup_latency.append(max(0.0, ku_j - ku_i) if (ku_j is not None and ku_i is not None) else 0.0)
            overlap.append((kd_j - ku_i) if (kd_j is not None and ku_i is not None) else 0.0)
            hold_ratio.append(dwell[i] / (flight_v + 1e-6))
            # behavioral flight logging
            k1 = self.key_order[i]; k2 = self.key_order[i+1]
            dg = f"{k1}->{k2}"
            beh_flight.setdefault(dg, []).append(flight_v)
        # pad lists to same lengths
        while len(flight) < n: flight.append(0.0)
        while len(inter_latency) < n: inter_latency.append(0.0)
        while len(upup_latency) < n: upup_latency.append(0.0)
        while len(overlap) < n: overlap.append(0.0)
        while len(hold_ratio) < n: hold_ratio.append(0.0)
        return dwell, flight, hold_ratio, inter_latency, upup_latency, overlap, {"dwell": beh_dwell, "flight": beh_flight}

    # -------------------------
    # Enrollment
    # -------------------------
    def enroll_sample(self):
        username = self.username_entry.get().strip()
        if username == "":
            messagebox.showwarning("No username", "Enter username to enroll.")
            return
        # compute features
        dwell, flight, hold, inter, upup, overlap, beh_sample = self.get_all_features()
        if len(dwell) == 0:
            messagebox.showwarning("No data", "Type the password to capture keystrokes.")
            return
        # prompt for password text to ensure same typed text across samples
        pwd = simpledialog.askstring("Enroll Password", f"Enter password text for user '{username}':", show='*', parent=self.root)
        if pwd is None:
            return
        rec = get_user_record(username)
        if rec is not None:
            stored_hash = rec[2]
            if hash_password(pwd) != stored_hash:
                messagebox.showerror("Password mismatch", "Entered password does not match stored password for this user.")
                return
        # feature vector for embedding
        vec = compute_feature_vector(dwell, flight, hold, inter, upup, overlap, normalize=self.normalize_var.get())
        # compute embedding if encoder available, else None
        emb = None
        if self.encoder is not None:
            try:
                emb = compute_embedding_from_vector(self.encoder, vec)
            except Exception as e:
                self.log(f"Embedding compute failed: {e}")
                emb = None
        # store in buffer
        self.enroll_buffer.setdefault(username, []).append((vec, pwd, beh_sample, emb))
        count = len(self.enroll_buffer[username])
        self.log(f"Collected enrollment sample #{count} for '{username}'. (behavioral keys: {len(beh_sample['dwell'])} dwell entries, {len(beh_sample['flight'])} digraphs)")
        self.password_entry.delete(0, tk.END)
        if count >= self.enroll_required.get():
            self.log(f"Collected required samples for '{username}'. Click Finish Enroll to finalize and save to DB.")

    def finish_enroll(self):
        username = self.username_entry.get().strip()
        if username == "" or username not in self.enroll_buffer or len(self.enroll_buffer[username]) == 0:
            messagebox.showwarning("No samples", "No enrollment samples for this user.")
            return
        entries = self.enroll_buffer[username]  # list of (vec, pwd, beh_sample, emb)
        # ensure passwords consistent
        pwds = set(p for _, p, _, _ in entries)
        if len(pwds) != 1:
            messagebox.showerror("Inconsistent passwords", "All enrollment samples must use the same password text.")
            return
        pwd = pwds.pop()
        pwd_hash = hash_password(pwd)
        # compute embeddings (use provided emb if existing, else compute now)
        embs = []
        if self.encoder is not None:
            for vec, _, _, emb in entries:
                if emb is not None:
                    embs.append(emb)
                else:
                    try:
                        embs.append(compute_embedding_from_vector(self.encoder, vec))
                    except Exception as e:
                        self.log(f"Embedding compute failed for a sample: {e}")
        # behavioral aggregation from collected samples
        beh_samples = [samp for _, _, samp, _ in entries]
        new_beh_template = aggregate_behavioral_samples(beh_samples)

        rec = get_user_record(username)
        if rec is None:
            # new user
            if len(embs) == 0:
                # no embeddings available - create placeholder mean embedding as zeros
                mean_emb = np.zeros(128, dtype=np.float32)
            else:
                mean_emb = np.mean(np.stack(embs, axis=0), axis=0)
            create_user(username, pwd_hash, mean_emb, behavioral_template=new_beh_template)
            self.log(f"Created new user '{username}' with {len(entries)} enroll samples (behavior keys: {len(new_beh_template.get('dwell_avg',{}))} dwell, {len(new_beh_template.get('flight_avg',{}))} flight).")
            messagebox.showinfo("Enroll Saved", f"User '{username}' created and templates saved.")
        else:
            # existing user: append embeddings & merge behavioral templates
            # append each emb if available
            for emb in embs:
                append_user_embedding(username, emb)
            # merge behavioral templates
            existing_beh = load_behavioral_from_blob(rec[4])
            merged = merge_behavioral_templates(existing_beh, new_beh_template)
            update_user_behavioral(username, merged)
            self.log(f"Appended {len(entries)} samples to existing user '{username}'. Behavioral template merged ({merged['n_samples']} total samples).")
            messagebox.showinfo("Enroll Updated", f"Added {len(entries)} samples to '{username}' templates.")
        # clear buffer and field
        self.enroll_buffer[username] = []
        self.password_entry.delete(0, tk.END)

    # -------------------------
    # Embedding scoring (same idea as v4)
    # -------------------------
    def score_against_user_embedding(self, emb: np.ndarray, username: str):
        rec = get_user_record(username)
        if rec is None:
            return None
        blob = rec[3]
        if blob is None:
            return None
        arr = load_templates_from_blob(blob)  # N x D
        sims = [cosine_similarity(emb, arr[i]) for i in range(arr.shape[0])]
        sims = np.array(sims)
        mean_sim = float(np.mean(sims))
        std_sim = float(np.std(sims))
        final = mean_sim - SIM_STD_PENALTY * std_sim
        return {"mean": mean_sim, "std": std_sim, "final": final, "raw": sims}

    # -------------------------
    # Verification
    # -------------------------
    def verify_login(self):
        username = self.username_entry.get().strip()
        pwd = self.password_entry.get().strip()
        if username == "" or pwd == "":
            messagebox.showwarning("Missing", "Enter username and password to verify.")
            return
        rec = get_user_record(username)
        if rec is None:
            messagebox.showerror("User not found", f"'{username}' not registered. Enroll first.")
            return
        stored_hash = rec[2]
        if hash_password(pwd) != stored_hash:
            self.log(f"❌ Incorrect password text for '{username}'.")
            messagebox.showerror("Wrong Password", "Entered password text is incorrect.")
            return

        # compute features and behavioral sample
        dwell, flight, hold, inter, upup, overlap, beh_sample = self.get_all_features()
        if len(dwell) == 0:
            messagebox.showwarning("No data", "Type the password to capture keystrokes.")
            return
        vec = compute_feature_vector(dwell, flight, hold, inter, upup, overlap, normalize=self.normalize_var.get())
        emb = None
        if self.encoder is not None:
            try:
                emb = compute_embedding_from_vector(self.encoder, vec)
            except Exception as e:
                self.log(f"Embedding compute failed: {e}")
                emb = None

        # get embedding score
        emb_score = None
        if emb is not None:
            emb_score = self.score_against_user_embedding(emb, username)

        # get behavioral template for user
        beh_tpl = load_behavioral_from_blob(rec[4])
        beh_sim_res = None
        if self.use_behavioral.get():
            beh_sim_res = behavioral_similarity(beh_tpl, beh_sample, dwell_weight=self.dwell_weight.get(), flight_weight=self.flight_weight.get())
        # compute combined final score
        w_emb = float(self.weight_embedding.get())
        w_beh = float(self.weight_behavioral.get())
        # normalize weights
        total_w = w_emb + w_beh
        if total_w <= 0:
            w_emb = 0.5; w_beh = 0.5; total_w = 1.0
        w_emb /= total_w; w_beh /= total_w

        # If behavioral requested but not available -> warn and fallback to embedding only
        if self.use_behavioral.get() and beh_tpl is None:
            self.log(f"⚠️ No behavioral template available for '{username}'. Falling back to embedding-only (if available).")
            beh_sim_res = None

        final_score = None
        components = {}
        if emb_score is not None and beh_sim_res is not None:
            # both available: combine embedding final & behavioral combined
            final_score = w_emb * emb_score["final"] + w_beh * beh_sim_res["combined"]
            components = {"emb_final": emb_score["final"], "beh_combined": beh_sim_res["combined"], "emb_mean": emb_score["mean"], "emb_std": emb_score["std"]}
        elif emb_score is not None:
            final_score = emb_score["final"]
            components = {"emb_final": emb_score["final"], "emb_mean": emb_score["mean"], "emb_std": emb_score["std"]}
        elif beh_sim_res is not None:
            final_score = beh_sim_res["combined"]
            components = {"beh_combined": beh_sim_res["combined"]}
        else:
            messagebox.showwarning("No verifier available", "Neither embedding nor behavioral template available for verification.")
            return

        # log and threshold check
        self.log(f"User '{username}' — final_score={final_score:.4f} components={components}")
        if final_score >= self.threshold.get():
            self.log("✅ Authentication successful — Password + Typing pattern match.")
            messagebox.showinfo("Login Success", f"Authentication success (score={final_score:.4f}).")
        else:
            self.log("❌ Authentication failed — Typing pattern mismatch.")
            # show best other candidate (optional) — compute by combining same way
            best_other = None; best_score = -999.0
            conn = sqlite3.connect(DB_PATH)
            cur = conn.cursor()
            cur.execute("SELECT username, templates, behavioral_template FROM users WHERE username != ?", (username,))
            for row in cur.fetchall():
                other_user = row[0]; other_blob = row[1]; other_beh_blob = row[2]
                # compute other embedding score if possible
                other_emb_score = None
                if emb is not None and other_blob is not None:
                    arr = load_templates_from_blob(other_blob)
                    sims = [cosine_similarity(emb, arr[i]) for i in range(arr.shape[0])]
                    sims = np.array(sims)
                    mean_o = float(np.mean(sims)); std_o = float(np.std(sims))
                    other_emb_score = mean_o - SIM_STD_PENALTY * std_o
                # compute other behavioral similarity
                other_beh_tpl = load_behavioral_from_blob(other_beh_blob)
                other_beh_res = None
                if beh_sample is not None and other_beh_tpl is not None:
                    other_beh_res = behavioral_similarity(other_beh_tpl, beh_sample, dwell_weight=self.dwell_weight.get(), flight_weight=self.flight_weight.get())
                # combine
                comb = None
                if other_emb_score is not None and other_beh_res is not None:
                    comb = w_emb * other_emb_score + w_beh * other_beh_res["combined"]
                elif other_emb_score is not None:
                    comb = other_emb_score
                elif other_beh_res is not None:
                    comb = other_beh_res["combined"]
                else:
                    comb = -999.0
                if comb > best_score:
                    best_score = comb; best_other = other_user
            conn.close()
            messagebox.showerror("Login Failed", f"Typing pattern mismatch.\nClosest other: {best_other} (score={best_score:.4f})")

        self.password_entry.delete(0, tk.END)

    # -------------------------
    # Identification (open-set)
    # -------------------------
    def identify_current(self):
        if self.encoder is None and not self.use_behavioral.get():
            messagebox.showwarning("Encoder/Behavioral", "Encoder loading or behavioral disabled.")
            return
        dwell, flight, hold, inter, upup, overlap, beh_sample = self.get_all_features()
        if len(dwell) == 0:
            messagebox.showwarning("No data", "Type to capture.")
            return
        vec = compute_feature_vector(dwell, flight, hold, inter, upup, overlap, normalize=self.normalize_var.get())
        emb = None
        if self.encoder is not None:
            try:
                emb = compute_embedding_from_vector(self.encoder, vec)
            except Exception as e:
                self.log(f"Embedding compute failed: {e}")
                emb = None

        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("SELECT username, templates, behavioral_template FROM users")
        best_user = None; best_score = -999.0
        for row in cur.fetchall():
            user = row[0]; blob = row[1]; beh_blob = row[2]
            emb_score_val = None
            if emb is not None and blob is not None:
                arr = load_templates_from_blob(blob)
                sims = [cosine_similarity(emb, arr[i]) for i in range(arr.shape[0])]
                mean_o = float(np.mean(sims)); std_o = float(np.std(sims))
                emb_score_val = mean_o - SIM_STD_PENALTY * std_o
            beh_tpl = load_behavioral_from_blob(beh_blob)
            beh_res = None
            if beh_tpl is not None and beh_sample is not None:
                beh_res = behavioral_similarity(beh_tpl, beh_sample, dwell_weight=self.dwell_weight.get(), flight_weight=self.flight_weight.get())
            # combine
            w_emb = float(self.weight_embedding.get()); w_beh = float(self.weight_behavioral.get())
            total_w = w_emb + w_beh
            if total_w <= 0: w_emb = w_beh = 0.5; total_w = 1.0
            w_emb /= total_w; w_beh /= total_w
            comb = -999.0
            if emb_score_val is not None and beh_res is not None:
                comb = w_emb * emb_score_val + w_beh * beh_res["combined"]
            elif emb_score_val is not None:
                comb = emb_score_val
            elif beh_res is not None:
                comb = beh_res["combined"]
            if comb > best_score:
                best_score = comb; best_user = user
        conn.close()
        self.log(f"Identification result: {best_user} (score={best_score:.4f})")
        messagebox.showinfo("Identification", f"Predicted: {best_user}\nScore: {best_score:.4f}")

    # -------------------------
    # Export DB (for backup)
    # -------------------------
    def export_db(self):
        path = filedialog.asksaveasfilename(defaultextension=".db", filetypes=[("SQLite DB", "*.db")])
        if not path:
            return
        import shutil
        shutil.copyfile(DB_PATH, path)
        messagebox.showinfo("Exported", f"Database exported to {path}")

# --------------------------
# Run
# --------------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = KeystrokeAdvancedGUI(root)
    root.mainloop()
