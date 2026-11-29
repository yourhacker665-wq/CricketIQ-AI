"""
CricketIQ AI - Adaptive Bowling Video Processor
"""

import csv
import math
import os
import shutil
import subprocess
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from ultralytics import YOLO


VIEW_OUTPUT_MAP = {
    "Front View": "front",
    "Right Side View": "right",
    "Left Side View": "left",
    "Rear View": "rear",
}

POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
    (27, 29), (29, 31), (24, 26), (26, 28), (28, 30),
    (30, 32), (27, 31), (28, 32),
]

CSV_FIELDS = [
    "frame", "time_sec", "track_id", "pose_detected", "phase",
    "head_x", "head_y", "left_shoulder_x", "left_shoulder_y",
    "right_shoulder_x", "right_shoulder_y", "left_hip_x", "left_hip_y",
    "right_hip_x", "right_hip_y", "left_knee_x", "left_knee_y",
    "right_knee_x", "right_knee_y", "left_ankle_x", "left_ankle_y",
    "right_ankle_x", "right_ankle_y", "shoulder_hip_separation_deg",
    "trunk_lean_deg", "front_knee_angle_deg", "bbox_x1", "bbox_y1",
    "bbox_x2", "bbox_y2"
]


def find_ffmpeg():
    path = shutil.which("ffmpeg")
    if path:
        return path

    try:
        import imageio_ffmpeg
        candidate = imageio_ffmpeg.get_ffmpeg_exe()
        if candidate and os.path.isfile(candidate):
            return candidate
    except Exception:
        pass

    return None


def reset_yolo_tracker(model):
    try:
        predictors = getattr(model, "predictor", None)
        trackers = getattr(predictors, "trackers", None)

        if trackers:
            for tracker in trackers:
                reset = getattr(tracker, "reset", None)
                if callable(reset):
                    reset()
    except Exception:
        pass


def _angle(a, b, c):
    if any(p is None for p in (a, b, c)):
        return None

    ba = np.array([a[0] - b[0], a[1] - b[1]], dtype=float)
    bc = np.array([c[0] - b[0], c[1] - b[1]], dtype=float)

    denom = np.linalg.norm(ba) * np.linalg.norm(bc)

    if denom < 1e-8:
        return None

    cosine = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)

    return float(np.degrees(np.arccos(cosine)))


def _line_angle(p1, p2):
    if p1 is None or p2 is None:
        return None

    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]

    return float(np.degrees(np.arctan2(dy, dx)))


def _make_pose_landmarker(model_path):
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    base_options = mp_python.BaseOptions(
        model_asset_path=str(model_path)
    )

    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.35,
        min_pose_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )

    return vision.PoseLandmarker.create_from_options(options)


def _bbox_from_result(result, frame_shape):
    if not result or not getattr(result, "boxes", None):
        return None, None

    if len(result.boxes) == 0:
        return None, None

    boxes = result.boxes

    xyxy = boxes.xyxy.cpu().numpy()

    confs = (
        boxes.conf.cpu().numpy()
        if boxes.conf is not None
        else np.ones(len(xyxy))
    )

    ids = (
        boxes.id.cpu().numpy().astype(int)
        if boxes.id is not None
        else np.full(len(xyxy), -1)
    )

    h, w = frame_shape[:2]
    candidates = []

    for box, conf, track_id in zip(xyxy, confs, ids):
        x1, y1, x2, y2 = [int(v) for v in box]

        x1 = max(0, x1)
        x2 = min(w - 1, x2)
        y1 = max(0, y1)
        y2 = min(h - 1, y2)

        area = max(0, x2 - x1) * max(0, y2 - y1)

        if area > 0:
            candidates.append(
                (area * float(conf), (x1, y1, x2, y2), int(track_id))
            )

    if not candidates:
        return None, None

    _, bbox, track_id = max(
        candidates,
        key=lambda item: item[0]
    )

    return bbox, track_id



def _prepare_cloud_video(video_path, output_dir, view_name):
    """Downscale and cap analysis FPS while preserving full action duration."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_name = VIEW_OUTPUT_MAP.get(view_name, "view")
    prepared_path = output_dir / f"analysis_input_{safe_name}.mp4"
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"{view_name}: cannot open uploaded video.")
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if not source_fps or not math.isfinite(source_fps) or source_fps < 1:
        source_fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width < 2 or height < 2:
        cap.release()
        raise RuntimeError(f"{view_name}: invalid video dimensions.")
    scale = min(1.0, 960.0 / float(max(width, height)))
    out_w = max(2, int(round(width * scale))) // 2 * 2
    out_h = max(2, int(round(height * scale))) // 2 * 2
    stride = max(1, int(math.ceil(source_fps / 24.0)))
    writer = cv2.VideoWriter(
        str(prepared_path), cv2.VideoWriter_fourcc(*"mp4v"),
        source_fps / stride, (out_w, out_h)
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"{view_name}: optimized video writer failed.")
    index = written = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index % stride == 0:
                if frame.shape[1] != out_w or frame.shape[0] != out_h:
                    frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
                writer.write(frame)
                written += 1
            index += 1
    finally:
        cap.release()
        writer.release()
    if written == 0 or not prepared_path.is_file() or prepared_path.stat().st_size < 1000:
        raise RuntimeError(f"{view_name}: optimized video could not be created.")
    return prepared_path


def _scan_target_track(video_path, yolo_model, progress_callback=None):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    selected = []
    frame_index = 0
    detection_stride = 3

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_index % detection_stride == 0:
            try:
                result = yolo_model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=[0],
                    conf=0.25,
                    iou=0.50,
                    imgsz=512,
                    max_det=6,
                    verbose=False
                )[0]
                bbox, track_id = _bbox_from_result(result, frame.shape)
            except Exception:
                bbox, track_id = None, None

            if bbox is not None:
                selected.append((frame_index, bbox, track_id))

        frame_index += 1
        if progress_callback and frame_index % 60 == 0:
            progress_callback(
                min(0.25, 0.25 * frame_index / total),
                f"Finding bowler: {frame_index}/{total}"
            )

    cap.release()
    if not selected:
        return {}

    counts = {}
    for _, _, tid in selected:
        counts[tid] = counts.get(tid, 0) + 1

    best_id = max(counts, key=counts.get)
    track_points = [
        (idx, bbox) for idx, bbox, tid in selected if tid == best_id
    ]

    boxes_by_frame = {}
    point_index = 0
    for frame_no in range(total):
        while (
            point_index + 1 < len(track_points)
            and abs(track_points[point_index + 1][0] - frame_no)
            <= abs(track_points[point_index][0] - frame_no)
        ):
            point_index += 1
        detected_frame, detected_box = track_points[point_index]
        if abs(detected_frame - frame_no) <= detection_stride:
            boxes_by_frame[frame_no] = detected_box

    return boxes_by_frame

def _landmark_points(pose_landmarks, width, height):
    points = {}

    if not pose_landmarks:
        return points

    for index, landmark in enumerate(pose_landmarks):
        visibility = getattr(landmark, "visibility", 1.0)

        if visibility is not None and visibility < 0.25:
            continue

        x = int(np.clip(landmark.x * width, 0, width - 1))
        y = int(np.clip(landmark.y * height, 0, height - 1))

        points[index] = (x, y)

    return points


def draw_pose(frame, points, bbox=None):
    h, w = frame.shape[:2]

    ref_dim = max(w, h)

    scale = max(
        0.85,
        min(2.0, ref_dim / 1280.0)
    )

    line_thickness = max(
        2,
        int(round(2.2 * scale))
    )

    joint_radius = max(
        3,
        int(round(3.5 * scale))
    )

    if bbox:
        x1, y1, x2, y2 = bbox

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (40, 220, 255),
            line_thickness
        )

    for a, b in POSE_CONNECTIONS:
        if a in points and b in points:
            cv2.line(
                frame,
                points[a],
                points[b],
                (50, 235, 90),
                line_thickness,
                cv2.LINE_AA
            )

    for point in points.values():
        cv2.circle(
            frame,
            point,
            joint_radius,
            (20, 80, 255),
            -1,
            cv2.LINE_AA
        )

        cv2.circle(
            frame,
            point,
            max(1, joint_radius // 2),
            (255, 255, 255),
            -1,
            cv2.LINE_AA
        )

    return frame


def _phase_for_frame(frame_no, total_frames):
    if total_frames <= 1:
        return "Action"

    ratio = frame_no / max(1, total_frames - 1)

    if ratio < 0.22:
        return "Run-up"

    if ratio < 0.42:
        return "Gather / Load-up"

    if ratio < 0.60:
        return "Delivery stride"

    if ratio < 0.72:
        return "Release window"

    return "Follow-through"


def _extract_metrics(points):

    def xy(index):
        return points.get(index)

    left_sh = xy(11)
    right_sh = xy(12)

    left_hip = xy(23)
    right_hip = xy(24)

    left_knee = xy(25)
    right_knee = xy(26)

    left_ankle = xy(27)
    right_ankle = xy(28)

    nose = xy(0)

    shoulder_angle = _line_angle(
        left_sh,
        right_sh
    )

    hip_angle = _line_angle(
        left_hip,
        right_hip
    )

    separation = None

    if shoulder_angle is not None and hip_angle is not None:
        separation = abs(
            (shoulder_angle - hip_angle + 180) % 360 - 180
        )

    mid_sh = None

    if left_sh and right_sh:
        mid_sh = (
            (left_sh[0] + right_sh[0]) // 2,
            (left_sh[1] + right_sh[1]) // 2
        )

    mid_hip = None

    if left_hip and right_hip:
        mid_hip = (
            (left_hip[0] + right_hip[0]) // 2,
            (left_hip[1] + right_hip[1]) // 2
        )

    trunk_lean = None

    if mid_sh and mid_hip:
        trunk_lean = abs(
            _line_angle(mid_hip, mid_sh) - (-90)
        )

        trunk_lean = min(
            trunk_lean,
            180 - trunk_lean
        )

    knee_angles = [
        _angle(left_hip, left_knee, left_ankle),
        _angle(right_hip, right_knee, right_ankle)
    ]

    knee_angles = [
        value for value in knee_angles
        if value is not None
    ]

    front_knee = (
        float(np.mean(knee_angles))
        if knee_angles
        else None
    )

    return {
        "head": nose,
        "left_shoulder": left_sh,
        "right_shoulder": right_sh,
        "left_hip": left_hip,
        "right_hip": right_hip,
        "left_knee": left_knee,
        "right_knee": right_knee,
        "left_ankle": left_ankle,
        "right_ankle": right_ankle,
        "shoulder_hip_separation_deg": separation,
        "trunk_lean_deg": trunk_lean,
        "front_knee_angle_deg": front_knee
    }


def _point_xy(metrics, key, axis):
    point = metrics.get(key)

    if point:
        return point[axis]

    return ""


def _write_csv(csv_path, rows):
    csv_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=CSV_FIELDS
        )

        writer.writeheader()
        writer.writerows(rows)


def finalize_h264_mp4(temp_source, output_path):
    temp_source = Path(temp_source)
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    ffmpeg = find_ffmpeg()

    if ffmpeg and temp_source.exists():

        command = [
            ffmpeg,
            "-y",
            "-i",
            str(temp_source),
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-acodec",
            "aac",
            "-movflags",
            "+faststart",
            str(output_path)
        ]

        try:
            completed = subprocess.run(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False
            )

            if (
                completed.returncode == 0
                and output_path.exists()
                and output_path.stat().st_size > 0
            ):
                temp_source.unlink(missing_ok=True)
                return str(output_path)

        except Exception:
            pass

    if temp_source.exists():

        if output_path.exists():
            output_path.unlink()

        shutil.move(
            str(temp_source),
            str(output_path)
        )

        return str(output_path)

    if output_path.exists() and output_path.stat().st_size > 0:
        return str(output_path)

    raise RuntimeError(
        "Video export failed: temporary output was not created."
    )


def process_one_view(
    view_name,
    video_path,
    output_dir,
    model_dir,
    yolo_model,
    pose_model_path,
    progress_callback=None
):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    suffix = VIEW_OUTPUT_MAP.get(
        view_name,
        "view"
    )

    output_video = (
        output_dir / f"technique_{suffix}.mp4"
    )

    output_csv = (
        output_dir / f"technique_{suffix}.csv"
    )

    temp_video = (
        output_dir / f"technique_{suffix}_temp.mp4"
    )

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(
            f"{view_name}: video open nahi hua: {video_path}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not fps or not math.isfinite(fps) or fps < 1:
        fps = 30.0

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    total = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    ) or 1

    if width < 2 or height < 2:
        cap.release()
        raise RuntimeError(
            f"{view_name}: invalid video dimensions."
        )

    cap.release()

    target_boxes = _scan_target_track(
        video_path,
        yolo_model,
        progress_callback
    )

    cap = cv2.VideoCapture(str(video_path))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(temp_video),
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError(
            f"{view_name}: output video writer start nahi hua."
        )

    pose_landmarker = _make_pose_landmarker(
        pose_model_path
    )

    rows = []
    frame_no = 0
    last_bbox = None

    try:

        while True:

            ok, frame = cap.read()

            if not ok:
                break

            bbox = target_boxes.get(
                frame_no,
                last_bbox
            )

            if bbox is not None:

                last_bbox = bbox

                x1, y1, x2, y2 = bbox

                pad_x = int(
                    (x2 - x1) * 0.12
                )

                pad_y = int(
                    (y2 - y1) * 0.10
                )

                cx1 = max(
                    0,
                    x1 - pad_x
                )

                cy1 = max(
                    0,
                    y1 - pad_y
                )

                cx2 = min(
                    width,
                    x2 + pad_x
                )

                cy2 = min(
                    height,
                    y2 + pad_y
                )

                crop = frame[
                    cy1:cy2,
                    cx1:cx2
                ]

            else:

                cx1 = 0
                cy1 = 0
                crop = frame

            points_full = {}

            if crop.size:
                # Bound MediaPipe inference dimensions to reduce cloud load.
                # The rendered/exported video remains at original resolution.
                crop_h, crop_w = crop.shape[:2]
                pose_max_dim = 640
                pose_scale = min(
                    1.0,
                    pose_max_dim / float(max(crop_w, crop_h))
                )

                if pose_scale < 1.0:
                    pose_frame = cv2.resize(
                        crop,
                        (
                            max(1, int(round(crop_w * pose_scale))),
                            max(1, int(round(crop_h * pose_scale)))
                        ),
                        interpolation=cv2.INTER_AREA
                    )
                else:
                    pose_frame = crop

                rgb = cv2.cvtColor(
                    pose_frame,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                timestamp_ms = int(
                    round(frame_no * 1000.0 / fps)
                )

                result = pose_landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms
                )

                if result.pose_landmarks:
                    pose_h, pose_w = pose_frame.shape[:2]
                    crop_points = _landmark_points(
                        result.pose_landmarks[0],
                        pose_w,
                        pose_h
                    )

                    inv_scale_x = crop_w / float(pose_w)
                    inv_scale_y = crop_h / float(pose_h)

                    points_full = {
                        key: (
                            int(round(value[0] * inv_scale_x)) + cx1,
                            int(round(value[1] * inv_scale_y)) + cy1
                        )
                        for key, value in crop_points.items()
                    }

            frame = draw_pose(
                frame,
                points_full,
                bbox
            )

            phase = _phase_for_frame(
                frame_no,
                total
            )

            cv2.putText(
                frame,
                f"{view_name} | {phase}",
                (22, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

            writer.write(frame)

            metrics = _extract_metrics(
                points_full
            )

            row = {
                "frame": frame_no,
                "time_sec": round(frame_no / fps, 3),
                "track_id": "",
                "pose_detected": bool(points_full),
                "phase": phase,

                "shoulder_hip_separation_deg":
                    metrics["shoulder_hip_separation_deg"]
                    if metrics["shoulder_hip_separation_deg"] is not None
                    else "",

                "trunk_lean_deg":
                    metrics["trunk_lean_deg"]
                    if metrics["trunk_lean_deg"] is not None
                    else "",

                "front_knee_angle_deg":
                    metrics["front_knee_angle_deg"]
                    if metrics["front_knee_angle_deg"] is not None
                    else "",

                "bbox_x1": bbox[0] if bbox else "",
                "bbox_y1": bbox[1] if bbox else "",
                "bbox_x2": bbox[2] if bbox else "",
                "bbox_y2": bbox[3] if bbox else ""
            }

            for key, prefix in [
                ("head", "head"),
                ("left_shoulder", "left_shoulder"),
                ("right_shoulder", "right_shoulder"),
                ("left_hip", "left_hip"),
                ("right_hip", "right_hip"),
                ("left_knee", "left_knee"),
                ("right_knee", "right_knee"),
                ("left_ankle", "left_ankle"),
                ("right_ankle", "right_ankle")
            ]:

                row[f"{prefix}_x"] = _point_xy(
                    metrics,
                    key,
                    0
                )

                row[f"{prefix}_y"] = _point_xy(
                    metrics,
                    key,
                    1
                )

            rows.append(row)

            frame_no += 1

            if progress_callback and frame_no % 10 == 0:

                progress_callback(
                    min(0.99, frame_no / total),
                    f"Processing {view_name}: {frame_no}/{total}"
                )

    finally:

        cap.release()
        writer.release()
        pose_landmarker.close()

    _write_csv(
        output_csv,
        rows
    )

    final_video = finalize_h264_mp4(
        temp_video,
        output_video
    )

    return {
        "view": view_name,
        "video": final_video,
        "csv": str(output_csv),
        "frames": len(rows),
        "pose_frames": sum(
            1 for row in rows
            if row["pose_detected"]
        )
    }


def process_uploaded_views(
    video_paths,
    output_dir,
    model_dir,
    progress_callback=None
):

    if not isinstance(video_paths, dict) or not video_paths:
        raise ValueError(
            "Kam se kam ek view video upload karo."
        )

    model_dir = Path(model_dir)
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    yolo_path = model_dir / "yolo11n.pt"
    pose_path = model_dir / "pose_landmarker.task"

    if not yolo_path.exists():
        raise FileNotFoundError(
            f"YOLO model nahi mila: {yolo_path}"
        )

    if not pose_path.exists():
        raise FileNotFoundError(
            f"Pose model nahi mila: {pose_path}"
        )

    valid_items = [
        (name, path)
        for name, path in video_paths.items()
        if path and Path(path).exists()
    ]

    if not valid_items:
        raise ValueError(
            "Uploaded video file path nahi mila. Videos dobara upload karo."
        )

    # Reduce cloud workload before importing/loading the AI models.
    prepared_items = []
    for view_name, video_path in valid_items:
        prepared = _prepare_cloud_video(video_path, output_dir / "optimized_inputs", view_name)
        prepared_items.append((view_name, str(prepared)))
    valid_items = prepared_items

    if progress_callback:
        progress_callback(
            0.01,
            "Loading AI models..."
        )

    # Limit CPU thread fan-out on small cloud containers.
    try:
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except Exception:
        pass

    yolo_model = YOLO(
        str(yolo_path)
    )

    reset_yolo_tracker(
        yolo_model
    )

    results = []
    total_views = len(valid_items)

    for index, (view_name, video_path) in enumerate(valid_items):

        if view_name not in VIEW_OUTPUT_MAP:
            continue

        def view_progress(fraction, message):

            if progress_callback:

                overall = (
                    index
                    + max(0.0, min(1.0, fraction))
                ) / total_views

                progress_callback(
                    overall,
                    message
                )

        result = process_one_view(
            view_name=view_name,
            video_path=video_path,
            output_dir=output_dir,
            model_dir=model_dir,
            yolo_model=yolo_model,
            pose_model_path=pose_path,
            progress_callback=view_progress
        )

        results.append(result)

        reset_yolo_tracker(
            yolo_model
        )

    if not results:
        raise ValueError(
            "Recognized view names nahi mile. "
            "Front/Right/Left/Rear View use karo."
        )

    if progress_callback:
        progress_callback(
            1.0,
            "All views processed."
        )

    return results