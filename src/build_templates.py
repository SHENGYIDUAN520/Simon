import argparse
import json
import os
from collections import defaultdict

import cv2
import numpy as np


def compute_embedding(image_path: str) -> np.ndarray:
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"cannot read image: {image_path}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (64, 64))
    normalized = resized.astype(np.float32) / 255.0
    vector = normalized.flatten()
    norm = np.linalg.norm(vector)
    if norm > 0:
        vector = vector / norm
    return vector


def build_db(sample_dir: str) -> dict[str, list[float]]:
    grouped: dict[str, list[np.ndarray]] = defaultdict(list)
    for filename in os.listdir(sample_dir):
        if not filename.lower().endswith(".jpg"):
            continue
        user_id = filename.split("_")[0]
        path = os.path.join(sample_dir, filename)
        grouped[user_id].append(compute_embedding(path))

    db: dict[str, list[float]] = {}
    for user_id, vectors in grouped.items():
        mean_vec = np.mean(np.stack(vectors), axis=0)
        norm = np.linalg.norm(mean_vec)
        if norm > 0:
            mean_vec = mean_vec / norm
        db[user_id] = mean_vec.astype(np.float32).tolist()
    return db


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build simple face template database")
    parser.add_argument("--sample-dir", default="artifacts/faces")
    parser.add_argument("--output", default="artifacts/face_templates.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not os.path.exists(args.sample_dir):
        raise FileNotFoundError(f"sample dir not found: {args.sample_dir}")
    db = build_db(args.sample_dir)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(db, f, ensure_ascii=False, indent=2)
    print(f"saved {len(db)} identities to {args.output}")


if __name__ == "__main__":
    main()
