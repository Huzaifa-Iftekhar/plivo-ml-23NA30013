import argparse
import csv
import os
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupShuffleSplit
from features import load_wav, speech_before, frame_energy_db, f0_contour

def get_voiced_segments(f0):
    # Returns list of (start_idx, end_idx) for contiguous voiced frames
    segments = []
    in_voiced = False
    start = 0
    for i, val in enumerate(f0):
        if val > 0 and not in_voiced:
            in_voiced = True
            start = i
        elif val == 0 and in_voiced:
            in_voiced = False
            segments.append((start, i))
    if in_voiced:
        segments.append((start, len(f0)))
    return segments

def extract_features(x, sr, pause_start, pause_index):
    # Use 2.5 seconds of audio strictly before the pause to respect causality
    seg = speech_before(x, sr, pause_start, window_s=2.5)
    
    # Defaults if audio segment is too short
    if len(seg) < sr // 5:
        return np.zeros(16, dtype=np.float32)
        
    e = frame_energy_db(seg, sr)
    f0 = f0_contour(seg, sr)
    
    voiced = f0[f0 > 0]
    
    # --- 1. Micro-Energy Deltas & Z-Score Normalization ---
    # Normalize energy by max energy in this window to handle loud/quiet speakers
    e_max = np.max(e) if len(e) > 0 else 1.0
    e_norm = e - e_max
    
    # Finer time-steps
    e_last_5 = e_norm[-5:].mean() if len(e) >= 5 else e_norm.mean()
    e_last_10 = e_norm[-10:].mean() if len(e) >= 10 else e_norm.mean()
    e_last_20 = e_norm[-20:].mean() if len(e) >= 20 else e_norm.mean()
    e_last_100 = e_norm[-100:].mean() if len(e) >= 100 else e_norm.mean()
    
    e_diff_micro = e_last_5 - e_last_20
    e_diff_macro = e_last_20 - e_last_100
    
    if len(e_norm) > 10:
        e_slope_micro = np.polyfit(np.arange(10), e_norm[-10:], 1)[0]
    else:
        e_slope_micro = 0.0

    # --- 2. Multi-Window Pitch (F0) Variance & Dynamics ---
    if len(voiced) >= 10:
        f0_last_10 = voiced[-10:]
        f0_last_50 = voiced[-50:] if len(voiced) >= 50 else voiced
        
        f0_mean_end = f0_last_10.mean()
        f0_var_end = np.var(f0_last_10)
        f0_var_macro = np.var(f0_last_50)
        f0_wobble = f0_var_end - f0_var_macro # wobble indicator
        
        f0_slope = np.polyfit(np.arange(len(f0_last_10)), f0_last_10, 1)[0]
    else:
        f0_mean_end = 0.0
        f0_var_end = 0.0
        f0_wobble = 0.0
        f0_slope = 0.0

    # --- 3. Final-Syllable Lengthening ---
    voiced_segs = get_voiced_segments(f0)
    if len(voiced_segs) > 0:
        # lengths in frames
        lengths = [end - start for start, end in voiced_segs]
        final_syl_len = lengths[-1]
        avg_syl_len = np.mean(lengths)
        syl_lengthening_ratio = final_syl_len / (avg_syl_len + 1e-6)
    else:
        final_syl_len = 0
        syl_lengthening_ratio = 1.0

    # --- 4. Context & Duration features ---
    speech_duration = len(seg) / sr
    
    last_50_f0 = f0[-50:] if len(f0) >= 50 else f0
    voicing_density = np.mean(last_50_f0 > 0)
    
    return np.array([
        e_last_5, e_last_20, e_diff_micro, e_diff_macro, e_slope_micro,
        f0_mean_end, f0_var_end, f0_wobble, f0_slope,
        final_syl_len, syl_lengthening_ratio,
        speech_duration, voicing_density, pause_index,
        e_max, len(voiced_segs)
    ], dtype=np.float32)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", default="predictions.csv")
    args = ap.parse_args()

    data_root = os.path.dirname(args.data_dir) # e.g. ../eot_data
    
    rows = []
    for lang in ["english", "hindi"]:
        lang_dir = os.path.join(data_root, lang)
        if not os.path.exists(lang_dir): continue
        for r in csv.DictReader(open(os.path.join(lang_dir, "labels.csv"))):
            r["full_path"] = os.path.join(lang_dir, r["audio_file"])
            rows.append(r)
            
    cache = {}
    X, y, groups, keys = [], [], [], []
    for r in rows:
        path = r["full_path"]
        if path not in cache:
            cache[path] = load_wav(path)
        x, sr = cache[path]
        
        pi = int(r["pause_index"])
        X.append(extract_features(x, sr, float(r["pause_start"]), pi))
        y.append(1 if r["label"] == "eot" else 0)
        groups.append(r["turn_id"])
        keys.append((r["turn_id"], r["pause_index"]))
    
    X, y = np.array(X), np.array(y)

    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
                  .split(X, y, groups))
    
    from sklearn.ensemble import RandomForestClassifier
    clf = RandomForestClassifier(n_estimators=100, min_samples_leaf=2, class_weight="balanced", random_state=42)
    clf.fit(X[tr], y[tr])
    
    print(f"held-out turn accuracy: {clf.score(X[te], y[te]):.3f} "
          f"(chance ~ {max(np.mean(y), 1-np.mean(y)):.3f})")

    # refit on everything for saving the final model
    clf.fit(X, y)
    
    # Save the model
    joblib.dump(clf, "model.pkl")
    print("Saved model to model.pkl")
    
    p = clf.predict_proba(X)[:, 1]
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for (tid, pi), pi_p in zip(keys, p):
            w.writerow([tid, pi, f"{pi_p:.4f}"])
    print(f"wrote {len(keys)} predictions -> {args.out}")

if __name__ == "__main__":
    main()
