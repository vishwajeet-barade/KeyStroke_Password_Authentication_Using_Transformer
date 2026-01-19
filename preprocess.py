import os
import json
import pandas as pd

RAW_DIR = "data/raw"
SESSIONS_DIR = "data/sessions"
META_FILE = "data/meta.csv"

os.makedirs(SESSIONS_DIR, exist_ok=True)

def parse_metadata(line):
    """Parse the first line of the file (metadata)."""
    parts = [p.strip() for p in line.split(",")]
    # Example: user001_(1),Male,18-25,Right-Handed,English,ISCED-6,Desktop,4-6
    user_session = parts[0]
    if "_(" in user_session:
        user_id = user_session.split("_(")[0].replace("user", "")
        session_id = user_session.split("_(")[1].replace(")", "")
    else:
        user_id, session_id = user_session, "1"

    return {
        "user_id": user_id,
        "session_id": session_id,
        "gender": parts[1] if len(parts) > 1 else None,
        "age": parts[2] if len(parts) > 2 else None,
        "handedness": parts[3] if len(parts) > 3 else None,
        "language": parts[4] if len(parts) > 4 else None,
        "education": parts[5] if len(parts) > 5 else None,
        "device": parts[6] if len(parts) > 6 else None,
        "phrase_id": parts[7] if len(parts) > 7 else None,
    }

def parse_session(lines):
    """Convert keystroke lines into structured events."""
    events = []
    for line in lines:
        if not line.strip():
            continue
        parts = line.split(",")
        phrase_id = parts[0].strip()
        
        # Original logic: get numbers, converting to float
        timings = []
        for x in parts[1:]:
            x_strip = x.strip()
            # Check if it's a valid number (int or float)
            if x_strip.isdigit() or x_strip.replace('.', '', 1).isdigit():
                timings.append(float(x_strip))

        events.append({
            "phrase_id": phrase_id,
            "timings": timings
        })
    return events

def preprocess():
    meta_rows = []

    for fname in os.listdir(RAW_DIR):
        if not fname.endswith(".txt"):
            continue

        raw_path = os.path.join(RAW_DIR, fname)
        with open(raw_path, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()

        if not lines:
            continue

        meta = parse_metadata(lines[0])
        events = parse_session(lines[1:]) # This will now contain all phrases
        
        # --- IMPORTANT FIX ---
        # Filter out phrases that had no timings, like '10-0'
        valid_events = [e for e in events if e.get("timings")]
        
        if not valid_events:
            print(f"Warning: No valid timing data found in {fname}. Skipping.")
            continue
        # --- END FIX ---

        session_file = f"user{meta['user_id']}_session{meta['session_id']}.json"
        session_path = os.path.join(SESSIONS_DIR, session_file)

        # Save only the valid events
        with open(session_path, "w") as f:
            json.dump(valid_events, f)

        meta["file_path"] = session_path
        meta_rows.append(meta)

    pd.DataFrame(meta_rows).to_csv(META_FILE, index=False)
    print(f"✅ Preprocessing complete: {len(meta_rows)} sessions saved to {META_FILE}")

if __name__ == "__main__":
    preprocess()