"""
实时摄像头预览：可选 Haar 人脸检测、按键保存样本、轻量模板匹配
（64×64 灰度特征 + 余弦相似度）。

识别同时要求「最低相似度」与「第一、二名分差（margin）」，
以在身份特征重叠时减少误接受。配置由 JSON 提供，见 config/camera.example.json。
"""
import argparse
import json
import os
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class CameraConfig:
    """从 JSON 加载的运行时参数（见 load_config）。"""
    # 采集设备与预览窗口
    camera_index: int = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    window_name: str = "RaspberryPi Capture Preview"
    save_preview_video: bool = False
    preview_video_path: str = "artifacts/preview.avi"
    # Haar 人脸检测（OpenCV 自带级联）
    enable_face_detection: bool = True
    face_scale_factor: float = 1.2
    face_min_neighbors: int = 5
    face_min_size: int = 80
    # 检测前 CLAHE：减轻光照不均、轻微晃动导致的漏检；树莓派上可改为 false 略省算力
    face_clahe: bool = True
    # 本帧未检出时沿用上一帧框的最多帧数，减轻 Faces 计数与画框闪烁；0 表示关闭
    face_hold_frames: int = 15
    # 按 s 保存人脸裁剪；下列过滤减少局部框、仅眼部等不合格样本
    enable_face_sampling: bool = True
    sample_save_dir: str = "artifacts/faces"
    sample_user_id: str = "user001"
    sample_only_largest_face: bool = True
    sample_min_face_size: int = 120
    sample_padding_ratio: float = 0.25
    sample_min_face_area_ratio: float = 0.04
    sample_require_eye_check: bool = True
    sample_min_eye_count: int = 1
    # 模板库由 build_templates.py 生成；接受身份需同时满足分数与 margin
    enable_recognition: bool = True
    recognition_threshold: float = 0.96
    recognition_margin_threshold: float = 0.03
    recognition_db_path: str = "artifacts/face_templates.json"


def load_config(config_path: str) -> CameraConfig:
    """从 JSON 读取配置；缺省字段使用 CameraConfig 中的默认值。"""
    with open(config_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return CameraConfig(
        camera_index=int(raw.get("camera_index", 0)),
        width=int(raw.get("width", 640)),
        height=int(raw.get("height", 480)),
        fps=int(raw.get("fps", 30)),
        window_name=str(raw.get("window_name", "RaspberryPi Capture Preview")),
        save_preview_video=bool(raw.get("save_preview_video", False)),
        preview_video_path=str(raw.get("preview_video_path", "artifacts/preview.avi")),
        enable_face_detection=bool(raw.get("enable_face_detection", True)),
        face_scale_factor=float(raw.get("face_scale_factor", 1.2)),
        face_min_neighbors=int(raw.get("face_min_neighbors", 5)),
        face_min_size=int(raw.get("face_min_size", 80)),
        face_clahe=bool(raw.get("face_clahe", True)),
        face_hold_frames=int(raw.get("face_hold_frames", 15)),
        enable_face_sampling=bool(raw.get("enable_face_sampling", True)),
        sample_save_dir=str(raw.get("sample_save_dir", "artifacts/faces")),
        sample_user_id=str(raw.get("sample_user_id", "user001")),
        sample_only_largest_face=bool(raw.get("sample_only_largest_face", True)),
        sample_min_face_size=int(raw.get("sample_min_face_size", 120)),
        sample_padding_ratio=float(raw.get("sample_padding_ratio", 0.25)),
        sample_min_face_area_ratio=float(raw.get("sample_min_face_area_ratio", 0.04)),
        sample_require_eye_check=bool(raw.get("sample_require_eye_check", True)),
        sample_min_eye_count=int(raw.get("sample_min_eye_count", 1)),
        enable_recognition=bool(raw.get("enable_recognition", True)),
        recognition_threshold=float(raw.get("recognition_threshold", 0.72)),
        recognition_margin_threshold=float(
            raw.get("recognition_margin_threshold", 0.02)
        ),
        recognition_db_path=str(raw.get("recognition_db_path", "artifacts/face_templates.json")),
    )


def create_writer(cfg: CameraConfig) -> Optional[cv2.VideoWriter]:
    """可选会话录像（XVID AVI）；关闭时返回 None。"""
    if not cfg.save_preview_video:
        return None
    os.makedirs(os.path.dirname(cfg.preview_video_path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    return cv2.VideoWriter(cfg.preview_video_path, fourcc, cfg.fps, (cfg.width, cfg.height))


def load_face_detector(cfg: CameraConfig) -> Optional[cv2.CascadeClassifier]:
    """正脸 Haar 级联；配置关闭检测时为 None。"""
    if not cfg.enable_face_detection:
        return None
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError(f"Cannot load face detector from {cascade_path}")
    return detector


def load_eye_detector(cfg: CameraConfig) -> Optional[cv2.CascadeClassifier]:
    """眼部级联，仅用于采样质量校验；关闭眼部检查时为 None。"""
    if not cfg.sample_require_eye_check:
        return None
    cascade_path = cv2.data.haarcascades + "haarcascade_eye.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError(f"Cannot load eye detector from {cascade_path}")
    return detector


def save_face_sample(
    frame,
    bbox,
    sample_dir: str,
    user_id: str,
    frame_id: int,
    face_id: int,
    padding_ratio: float,
) -> Optional[str]:
    """按 bbox 对称扩边裁剪并写入 JPG；失败返回 None。"""
    x, y, w, h = bbox
    frame_h, frame_w = frame.shape[:2]
    pad_w = int(w * padding_ratio)
    pad_h = int(h * padding_ratio)
    x1 = max(0, x - pad_w)
    y1 = max(0, y - pad_h)
    x2 = min(frame_w, x + w + pad_w)
    y2 = min(frame_h, y + h + pad_h)
    if x2 <= x1 or y2 <= y1:
        print(f"[sample] crop invalid (x1={x1},x2={x2},y1={y1},y2={y2}), skip save")
        return None
    face_crop = frame[y1:y2, x1:x2]
    if face_crop is None or face_crop.size == 0:
        print("[sample] empty crop, skip save")
        return None
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    os.makedirs(sample_dir, exist_ok=True)
    output_path = os.path.join(
        sample_dir, f"{user_id}_{timestamp}_f{frame_id:06d}_i{face_id}.jpg"
    )
    ok = cv2.imwrite(output_path, face_crop)
    if not ok:
        print(f"[sample] imwrite failed -> {output_path}")
        return None
    return output_path


def compute_embedding(face_crop) -> np.ndarray:
    """64×64 灰度展平后 L2 归一化（4096 维），须与 build_templates 一致。"""
    gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (64, 64))
    normalized = resized.astype(np.float32) / 255.0
    vector = normalized.flatten()
    norm = np.linalg.norm(vector)
    if norm > 0:
        vector = vector / norm
    return vector


def load_recognition_db(cfg: CameraConfig) -> dict[str, np.ndarray]:
    """从 build_templates 生成的 JSON 加载 身份 -> 特征向量。"""
    if not cfg.enable_recognition:
        return {}
    if not os.path.exists(cfg.recognition_db_path):
        print(f"[recognition] db not found: {cfg.recognition_db_path}")
        return {}
    with open(cfg.recognition_db_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    db: dict[str, np.ndarray] = {}
    for user_id, embedding in raw.items():
        db[user_id] = np.array(embedding, dtype=np.float32)
    print(f"[recognition] loaded {len(db)} identities from db")
    return db


def recognize_face(face_crop, db: dict[str, np.ndarray]) -> tuple[str, float, float]:
    """返回 (最佳身份, 最高余弦相似度, 次高相似度)，供 margin 门限使用。"""
    if not db:
        return "unknown", 0.0, 0.0
    emb = compute_embedding(face_crop)
    best_user = "unknown"
    best_score = -1.0
    second_score = -1.0
    for user_id, ref in db.items():
        score = float(np.dot(emb, ref))
        if score > best_score:
            second_score = best_score
            best_score = score
            best_user = user_id
        elif score > second_score:
            second_score = score
    if second_score < 0:
        second_score = 0.0
    return best_user, max(best_score, 0.0), max(second_score, 0.0)


def run_capture(cfg: CameraConfig) -> None:
    """主循环：取帧、检测与绘制、可选识别叠字、按 s 采样保存。"""
    cap = cv2.VideoCapture(cfg.camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {cfg.camera_index}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
    cap.set(cv2.CAP_PROP_FPS, cfg.fps)

    writer = create_writer(cfg)
    detector = load_face_detector(cfg)
    eye_detector = load_eye_detector(cfg)
    recognition_db = load_recognition_db(cfg)
    print("Capture started. Press 'q' to quit.")
    print(
        f"Target settings -> camera={cfg.camera_index}, "
        f"resolution={cfg.width}x{cfg.height}, fps={cfg.fps}"
    )
    print(
        f"Face detection -> enabled={cfg.enable_face_detection}, "
        f"clahe={cfg.face_clahe}, hold_frames={cfg.face_hold_frames}"
    )
    print(
        f"Face sampling -> enabled={cfg.enable_face_sampling}, "
        f"user={cfg.sample_user_id}"
    )
    print(
        f"Sampling policy -> only_largest={cfg.sample_only_largest_face}, "
        f"min_size={cfg.sample_min_face_size}, pad={cfg.sample_padding_ratio}, "
        f"min_area_ratio={cfg.sample_min_face_area_ratio}, "
        f"eye_check={cfg.sample_require_eye_check}, min_eye={cfg.sample_min_eye_count}"
    )
    print(
        f"Recognition -> enabled={cfg.enable_recognition}, "
        f"threshold={cfg.recognition_threshold}, "
        f"margin={cfg.recognition_margin_threshold}, "
        f"db={cfg.recognition_db_path}"
    )
    print("Controls -> press 'q' to quit, press 's' to save detected faces")

    frame_count = 0
    started_at = time.time()
    last_fps_log = started_at
    clahe = (
        cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) if cfg.face_clahe else None
    )
    last_faces_arr: Optional[np.ndarray] = None
    hold_left = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Warning: frame read failed, retrying...")
                time.sleep(0.05)
                continue

            frame_count += 1
            now = time.time()
            elapsed = max(now - started_at, 1e-6)
            current_fps = frame_count / elapsed
            face_count = 0
            # raw_faces：本帧检测器真实输出；faces：可与滞留框合并，用于绘制与识别叠字
            raw_faces = np.empty((0, 4), dtype=np.int32)
            faces = raw_faces

            if detector is not None:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if clahe is not None:
                    gray = clahe.apply(gray)
                raw_faces = detector.detectMultiScale(
                    gray,
                    scaleFactor=cfg.face_scale_factor,
                    minNeighbors=cfg.face_min_neighbors,
                    minSize=(cfg.face_min_size, cfg.face_min_size),
                )
                raw_faces = np.asarray(raw_faces, dtype=np.int32)
                if raw_faces.ndim == 1 and raw_faces.size == 4:
                    raw_faces = raw_faces.reshape(1, 4)
                elif raw_faces.size == 0:
                    raw_faces = np.empty((0, 4), dtype=np.int32)

                if len(raw_faces) > 0:
                    faces = raw_faces
                    last_faces_arr = raw_faces.copy()
                    hold_left = cfg.face_hold_frames
                elif (
                    cfg.face_hold_frames > 0
                    and last_faces_arr is not None
                    and hold_left > 0
                ):
                    faces = last_faces_arr
                    hold_left -= 1
                else:
                    faces = np.empty((0, 4), dtype=np.int32)

                face_count = len(faces)
                for (x, y, w, h) in faces:
                    label = "face"
                    if cfg.enable_recognition and recognition_db:
                        face_crop = frame[y : y + h, x : x + w]
                        user_id, best_score, second_score = recognize_face(
                            face_crop, recognition_db
                        )
                        # 同时要求高相似度与与第二名的明显分差，抑制误识别。
                        margin = best_score - second_score
                        if (
                            best_score >= cfg.recognition_threshold
                            and margin >= cfg.recognition_margin_threshold
                        ):
                            label = f"{user_id} {best_score:.2f}"
                        else:
                            label = f"unknown {best_score:.2f}"
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (50, 220, 50), 2)
                    cv2.putText(
                        frame,
                        label,
                        (x, max(y - 8, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (50, 220, 50),
                        1,
                    )

            cv2.putText(
                frame,
                f"FPS: {current_fps:.2f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                frame,
                f"Faces: {face_count}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (50, 220, 50),
                2,
            )

            if writer is not None:
                writer.write(frame)

            cv2.imshow(cfg.window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                if not cfg.enable_face_sampling:
                    print("[sample] disabled by config, skip save")
                elif detector is None:
                    print("[sample] detection disabled, no face to save")
                elif len(raw_faces) == 0:
                    print(
                        "[sample] 本帧检测器未检出人脸；"
                        "若画面仍有框，仅为滞留显示，不保存以避免位移后裁错"
                    )
                else:
                    candidate_faces = []
                    frame_area = max(frame.shape[0] * frame.shape[1], 1)
                    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    for bbox in raw_faces:
                        x, y, w, h = bbox
                        # 过滤过小或宽高比异常的框，避免保存到「只有眼睛」的裁剪。
                        if min(w, h) < cfg.sample_min_face_size:
                            continue
                        area_ratio = (w * h) / frame_area
                        if area_ratio < cfg.sample_min_face_area_ratio:
                            continue
                        ratio = w / max(h, 1)
                        if ratio < 0.65 or ratio > 1.55:
                            continue
                        if eye_detector is not None:
                            roi = gray_frame[y : y + h, x : x + w]
                            eyes = eye_detector.detectMultiScale(
                                roi,
                                scaleFactor=1.1,
                                minNeighbors=4,
                                minSize=(12, 12),
                            )
                            if len(eyes) < cfg.sample_min_eye_count:
                                continue
                        candidate_faces.append(bbox)

                    if not candidate_faces:
                        print("[sample] all detected boxes filtered out by sampling policy")
                        continue

                    if cfg.sample_only_largest_face:
                        candidate_faces = [max(candidate_faces, key=lambda b: b[2] * b[3])]

                    for idx, bbox in enumerate(candidate_faces):
                        output_path = save_face_sample(
                            frame,
                            bbox,
                            sample_dir=cfg.sample_save_dir,
                            user_id=cfg.sample_user_id,
                            frame_id=frame_count,
                            face_id=idx,
                            padding_ratio=cfg.sample_padding_ratio,
                        )
                        if output_path:
                            print(f"[sample] saved -> {output_path}")
            if key == ord("q"):
                break

            if now - last_fps_log >= 3:
                print(
                    f"[runtime] frames={frame_count}, avg_fps={current_fps:.2f}, "
                    f"faces={face_count}"
                )
                last_fps_log = now
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        total_elapsed = max(time.time() - started_at, 1e-6)
        print(
            f"Capture stopped. total_frames={frame_count}, "
            f"avg_fps={frame_count / total_elapsed:.2f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="树莓派/PC 摄像头采集与人脸流水线")
    parser.add_argument(
        "--config",
        default="config/camera.example.json",
        help="摄像头与流水线 JSON 配置文件路径",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    run_capture(cfg)


if __name__ == "__main__":
    main()
