import argparse
import csv
import os
import joblib
import numpy as np
from features import load_wav, speech_before, frame_energy_db, f0_contour
from train import extract_features

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", default="predictions.csv")
    args = ap.parse_args()

    # Determine script dir to load model.pkl relative to it
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, "model.pkl")
    
    clf = joblib.load(model_path)
    
    rows = list(csv.DictReader(open(os.path.join(args.data_dir, "labels.csv"))))
    cache = {}
    
    out_rows = []
    
    for r in rows:
        path = os.path.join(args.data_dir, r["audio_file"])
        if path not in cache:
            cache[path] = load_wav(path)
        x, sr = cache[path]
        
        pi = int(r["pause_index"])
        feat = extract_features(x, sr, float(r["pause_start"]), pi)
        
        p = clf.predict_proba([feat])[0, 1]
        
        out_rows.append({
            "turn_id": r["turn_id"],
            "pause_index": r["pause_index"],
            "p_eot": f"{p:.4f}"
        })
        
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["turn_id", "pause_index", "p_eot"])
        w.writeheader()
        w.writerows(out_rows)
        
    print(f"wrote {len(out_rows)} predictions -> {args.out}")

if __name__ == "__main__":
    main()
