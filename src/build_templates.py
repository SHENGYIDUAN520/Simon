"""
将 artifacts/faces 下的人脸裁剪按用户聚合成每用户一个模板向量。

文件名须为 userId_... 开头（与 capture_pipeline 保存规则一致）。
特征与 capture_pipeline.compute_embedding 相同（64×64 灰度、L2 归一化）；
每用户模板为多样本向量均值后再归一化。
"""
import argparse
import json
import os
from collections import defaultdict

import cv2
import numpy as np


def compute_embedding(image_path: str) -> np.ndarray:
    """与在线 capture_pipeline 相同的 4096 维特征，须保持实现一致。"""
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
    """按文件名 userId 前缀分组 JPG，每用户取嵌入均值；输出可 JSON 序列化的浮点列表。"""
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
    parser = argparse.ArgumentParser(description="从人脸样本目录构建轻量模板库 JSON")
    parser.add_argument("--sample-dir", default="artifacts/faces", help="人脸 JPG 所在目录")
    parser.add_argument("--output", default="artifacts/face_templates.json", help="输出模板 JSON 路径")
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
