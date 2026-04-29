import json
import os
from collections import defaultdict

import cv2
import numpy as np


def embed(face_crop_path: str) -> np.ndarray:
    img = cv2.imread(face_crop_path)
    if img is None:
        raise RuntimeError(f"cannot read image: {face_crop_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (64, 64))
    vec = (resized.astype(np.float32) / 255.0).flatten()
    n = np.linalg.norm(vec)
    if n > 0:
        vec = vec / n
    return vec


def main() -> None:
    db_path = "artifacts/face_templates.json"
    samples_glob_dir = "artifacts/faces"

    if not os.path.exists(db_path):
        raise FileNotFoundError(db_path)
    if not os.path.isdir(samples_glob_dir):
        raise FileNotFoundError(samples_glob_dir)

    with open(db_path, "r", encoding="utf-8") as f:
        raw_db = json.load(f)

    db = {}
    for user_id, embedding in raw_db.items():
        vec = np.array(embedding, dtype=np.float32)
        n = np.linalg.norm(vec)
        if n > 0:
            vec = vec / n
        db[user_id] = vec

    samples = [
        os.path.join(samples_glob_dir, name)
        for name in os.listdir(samples_glob_dir)
        if name.lower().endswith(".jpg")
    ]
    if not samples:
        raise RuntimeError(f"no samples found in {samples_glob_dir}")

    by_user = defaultdict(list)
    for p in samples:
        user = os.path.basename(p).split("_")[0]
        by_user[user].append(p)

    positives = []
    negatives = []

    # For each sample, pos = similarity to its true user's template
    # neg = similarity to the best "other identity" template.
    for true_user, paths in by_user.items():
        if true_user not in db:
            continue
        for p in paths:
            vec = embed(p)
            pos = float(np.dot(vec, db[true_user]))
            best_other = None
            for other_user, ref_vec in db.items():
                if other_user == true_user:
                    continue
                score = float(np.dot(vec, ref_vec))
                best_other = score if best_other is None else max(best_other, score)
            neg = float(best_other) if best_other is not None else 0.0
            positives.append(pos)
            negatives.append(neg)

    positives = np.array(positives, dtype=np.float32)
    negatives = np.array(negatives, dtype=np.float32)

    print(f"db identities: {sorted(db.keys())}")
    print(f"sample count: pos={len(positives)}, neg={len(negatives)}")
    print(
        "pos stats: ",
        f"min={positives.min():.4f} mean={positives.mean():.4f} max={positives.max():.4f}",
    )
    print(
        "neg stats: ",
        f"min={negatives.min():.4f} mean={negatives.mean():.4f} max={negatives.max():.4f}",
    )

    def tpr_fpr(t: float) -> tuple[float, float]:
        tpr = float((positives >= t).mean())
        fpr = float((negatives >= t).mean())
        return tpr, fpr

    candidates = []
    # Scan a reasonable range.
    for i in range(55, 96):
        t = i / 100.0
        tpr, fpr = tpr_fpr(t)
        candidates.append((t, tpr, fpr))

    # Constraint: TPR>=0.95 and FPR<=0.05
    ok = [c for c in candidates if c[1] >= 0.95 and c[2] <= 0.05]
    if ok:
        # Choose the highest threshold among acceptable ones to reduce false accepts.
        t, tpr, fpr = sorted(ok, key=lambda x: x[0])[-1]
        print(f"recommended threshold (constraint met): {t:.2f} (tpr={tpr:.3f}, fpr={fpr:.3f})")
    else:
        # Otherwise choose best (tpr - fpr), with tie-break by larger t.
        best = max(candidates, key=lambda x: (x[1] - x[2], x[0]))
        t, tpr, fpr = best
        print(
            "recommended threshold (constraint not met): "
            f"{t:.2f} (tpr={tpr:.3f}, fpr={fpr:.3f})"
        )

    # Evaluate a couple of typical thresholds.
    for t in [0.72, 0.75, 0.80, 0.85, 0.90]:
        tpr, fpr = tpr_fpr(t)
        print(f"threshold {t:.2f} -> tpr={tpr:.3f}, fpr={fpr:.3f}")


if __name__ == "__main__":
    main()

