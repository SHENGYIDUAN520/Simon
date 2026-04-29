import json
import glob
import os
from collections import defaultdict

import cv2
import numpy as np


def embed(face_crop_path: str) -> np.ndarray:
    img = cv2.imread(face_crop_path)
    if img is None:
        raise RuntimeError(f"cannot read {face_crop_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (64, 64))
    vec = (resized.astype(np.float32) / 255.0).flatten()
    n = np.linalg.norm(vec)
    if n > 0:
        vec = vec / n
    return vec


def main() -> None:
    db_path = "artifacts/face_templates.json"
    sample_dir = "artifacts/faces"

    with open(db_path, "r", encoding="utf-8") as f:
        raw_db = json.load(f)
    db: dict[str, np.ndarray] = {}
    for user_id, embedding in raw_db.items():
        vec = np.array(embedding, dtype=np.float32)
        n = np.linalg.norm(vec)
        db[user_id] = vec / n if n > 0 else vec

    samples = glob.glob(os.path.join(sample_dir, "*.jpg"))
    if not samples:
        raise RuntimeError(f"no samples in {sample_dir}")

    vals = []
    users = sorted(db.keys())
    # This evaluator assumes a small number of identities; works for 2 identities too.
    for p in samples:
        base = os.path.basename(p)
        true_user = base.split("_")[0]
        if true_user not in db:
            continue
        vec = embed(p)
        # compute scores to all templates
        scores = []
        for uid, ref in db.items():
            scores.append((uid, float(np.dot(vec, ref))))
        scores.sort(key=lambda x: x[1], reverse=True)
        best_uid, best_score = scores[0]
        second_score = scores[1][1] if len(scores) > 1 else 0.0
        margin = best_score - second_score
        correct = best_uid == true_user
        vals.append((best_score, margin, correct))

    N = len(vals)
    print(f"N={N}, identities={sorted(db.keys())}")

    def metrics(t: float, m: float):
        accepted = [v[0] >= t and v[1] >= m for v in vals]
        if not any(accepted):
            return 0.0, 0.0, 0.0
        accepted_correct = sum(1 for i, a in enumerate(accepted) if a and vals[i][2])
        accepted_incorrect = sum(1 for i, a in enumerate(accepted) if a and (not vals[i][2]))
        accept_rate = sum(accepted) / N
        acc_correct_rate = accepted_correct / N
        acc_incorrect_rate = accepted_incorrect / N
        return acc_correct_rate, acc_incorrect_rate, accept_rate

    # grid search for best tradeoff: maximize accepted_correct_rate,
    # while keeping accepted_incorrect_rate low.
    best = None
    for t in np.linspace(0.85, 0.98, 14):
        for m in np.linspace(0.00, 0.08, 17):
            acc_correct_rate, acc_incorrect_rate, acc_rate = metrics(float(t), float(m))
            # Constraints proxy: keep incorrect low relative to total.
            if acc_correct_rate >= 0.75 and acc_incorrect_rate <= 0.05:
                # pick higher accepted rate then higher t
                cand = (acc_rate, float(t), float(m), acc_correct_rate, acc_incorrect_rate)
                if best is None or cand > best:
                    best = cand

    # if constraints not met, show a couple top points by margin
    if best is None:
        # pick minimal incorrect
        candidates = []
        for t in np.linspace(0.85, 0.98, 14):
            for m in np.linspace(0.00, 0.08, 17):
                acc_correct_rate, acc_incorrect_rate, acc_rate = metrics(float(t), float(m))
                candidates.append((acc_incorrect_rate, -acc_correct_rate, -acc_rate, t, m))
        candidates.sort()
        top = candidates[:10]
        print("no solution with constraints; top candidates (incorrect_rate, -correct_rate, -accept_rate, t, m):")
        for c in top:
            inc_rate, neg_corr, neg_acc, t, m = c
            acc_correct_rate, acc_incorrect_rate, acc_rate = metrics(float(t), float(m))
            print(f"t={t:.2f}, m={m:.3f} -> correct_rate={acc_correct_rate:.3f}, incorrect_rate={acc_incorrect_rate:.3f}, accept_rate={acc_rate:.3f}")
    else:
        accept_rate, t, m, acc_correct_rate, acc_incorrect_rate = best
        print(
            f"recommended: t={t:.2f}, m={m:.3f} -> correct_rate={acc_correct_rate:.3f}, "
            f"incorrect_rate={acc_incorrect_rate:.3f}, accept_rate={accept_rate:.3f}"
        )


if __name__ == "__main__":
    main()

