import cv2
import os
import math
import csv
import numpy as np
import mediapipe as mp
from ultralytics import YOLO


# ============================================================
# CRICKETIQ AI
# 4-VIEW BOWLING BIOMECHANICS ANALYZER
# ============================================================

VIDEO_FILES = {
    "FRONT": "front.mp4",
    "RIGHT": "right.mp4",
    "LEFT": "left.mp4",
    "REAR": "rear.mp4",
}

OUTPUT_FILES = {
    "FRONT": "biomech_front.mp4",
    "RIGHT": "biomech_right.mp4",
    "LEFT": "biomech_left.mp4",
    "REAR": "biomech_rear.mp4",
}

YOLO_MODEL = "yolo11n.pt"
POSE_MODEL = "pose_landmarker.task"

CSV_FILES = {
    "FRONT": "biomech_front.csv",
    "RIGHT": "biomech_right.csv",
    "LEFT": "biomech_left.csv",
    "REAR": "biomech_rear.csv",
}


# ============================================================
# MEDIAPIPE LANDMARK INDICES
# ============================================================

NOSE = 0

LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12

LEFT_ELBOW = 13
RIGHT_ELBOW = 14

LEFT_WRIST = 15
RIGHT_WRIST = 16

LEFT_HIP = 23
RIGHT_HIP = 24

LEFT_KNEE = 25
RIGHT_KNEE = 26

LEFT_ANKLE = 27
RIGHT_ANKLE = 28

LEFT_HEEL = 29
RIGHT_HEEL = 30

LEFT_FOOT = 31
RIGHT_FOOT = 32


# ============================================================
# CLEAN BODY CONNECTIONS
# FACE CONNECTIONS REMOVED
# ============================================================

BODY_CONNECTIONS = [
    (LEFT_SHOULDER, RIGHT_SHOULDER),

    (LEFT_SHOULDER, LEFT_ELBOW),
    (LEFT_ELBOW, LEFT_WRIST),

    (RIGHT_SHOULDER, RIGHT_ELBOW),
    (RIGHT_ELBOW, RIGHT_WRIST),

    (LEFT_SHOULDER, LEFT_HIP),
    (RIGHT_SHOULDER, RIGHT_HIP),

    (LEFT_HIP, RIGHT_HIP),

    (LEFT_HIP, LEFT_KNEE),
    (LEFT_KNEE, LEFT_ANKLE),

    (RIGHT_HIP, RIGHT_KNEE),
    (RIGHT_KNEE, RIGHT_ANKLE),

    (LEFT_ANKLE, LEFT_HEEL),
    (LEFT_HEEL, LEFT_FOOT),

    (RIGHT_ANKLE, RIGHT_HEEL),
    (RIGHT_HEEL, RIGHT_FOOT),
]


# ============================================================
# SETTINGS
# ============================================================

YOLO_CONFIDENCE = 0.25
POSE_CONFIDENCE = 0.35

# Small professional-looking skeleton
JOINT_RADIUS = 3
LINE_THICKNESS = 2

MIN_POSE_VISIBILITY = 0.25


# ============================================================
# BASIC MATH
# ============================================================

def clamp(value, low, high):
    return max(low, min(high, value))


def distance(p1, p2):
    if p1 is None or p2 is None:
        return 0.0

    return math.sqrt(
        (p1[0] - p2[0]) ** 2 +
        (p1[1] - p2[1]) ** 2
    )


def midpoint(p1, p2):
    if p1 is None or p2 is None:
        return None

    return (
        (p1[0] + p2[0]) / 2.0,
        (p1[1] + p2[1]) / 2.0
    )


def angle_3_points(a, b, c):
    """
    Angle ABC in degrees.
    """

    if a is None or b is None or c is None:
        return None

    ba = np.array([
        a[0] - b[0],
        a[1] - b[1]
    ], dtype=float)

    bc = np.array([
        c[0] - b[0],
        c[1] - b[1]
    ], dtype=float)

    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)

    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return None

    cos_angle = np.dot(ba, bc) / (norm_ba * norm_bc)

    cos_angle = clamp(cos_angle, -1.0, 1.0)

    return math.degrees(math.acos(cos_angle))


def angle_between_vectors(v1, v2):
    if v1 is None or v2 is None:
        return None

    a = np.array(v1, dtype=float)
    b = np.array(v2, dtype=float)

    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)

    if na < 1e-6 or nb < 1e-6:
        return None

    value = np.dot(a, b) / (na * nb)

    value = clamp(value, -1.0, 1.0)

    return math.degrees(math.acos(value))


def safe_round(value, digits=1):
    if value is None:
        return None

    return round(float(value), digits)


# ============================================================
# YOLO TARGET
# ============================================================

def get_yolo_target(model, frame, previous_center=None):

    results = model.track(
        frame,
        persist=True,
        classes=[0],
        conf=YOLO_CONFIDENCE,
        verbose=False
    )

    if not results:
        return None, None

    result = results[0]

    if result.boxes is None:
        return None, None

    candidates = []

    boxes = result.boxes

    for i in range(len(boxes)):

        xyxy = boxes.xyxy[i].cpu().numpy()

        x1, y1, x2, y2 = map(int, xyxy)

        confidence = float(boxes.conf[i])

        track_id = None

        if boxes.id is not None:
            track_id = int(boxes.id[i])

        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        width = max(1, x2 - x1)
        height = max(1, y2 - y1)

        area = width * height

        score = confidence

        if previous_center is not None:

            d = math.sqrt(
                (cx - previous_center[0]) ** 2 +
                (cy - previous_center[1]) ** 2
            )

            frame_diagonal = math.sqrt(
                frame.shape[1] ** 2 +
                frame.shape[0] ** 2
            )

            closeness = 1.0 - min(
                d / frame_diagonal,
                1.0
            )

            score += closeness * 0.8

        score += min(area / (frame.shape[0] * frame.shape[1]), 1.0) * 0.15

        candidates.append({
            "box": (x1, y1, x2, y2),
            "center": (cx, cy),
            "track_id": track_id,
            "score": score
        })

    if not candidates:
        return None, None

    candidates.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    target = candidates[0]

    return target["box"], target["center"]


# ============================================================
# MEDIAPIPE POSE
# ============================================================

def create_pose_landmarker():

    BaseOptions = mp.tasks.BaseOptions

    PoseLandmarker = mp.tasks.vision.PoseLandmarker

    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions

    VisionRunningMode = mp.tasks.vision.RunningMode

    options = PoseLandmarkerOptions(

        base_options=BaseOptions(
            model_asset_path=POSE_MODEL
        ),

        running_mode=VisionRunningMode.VIDEO,

        num_poses=1,

        min_pose_detection_confidence=POSE_CONFIDENCE,

        min_pose_presence_confidence=POSE_CONFIDENCE,

        min_tracking_confidence=POSE_CONFIDENCE
    )

    return PoseLandmarker.create_from_options(options)


# ============================================================
# POSE EXTRACTION
# ============================================================

def extract_pose(
    landmarker,
    frame,
    bbox,
    timestamp_ms
):

    if bbox is None:
        return None

    h, w = frame.shape[:2]

    x1, y1, x2, y2 = bbox

    padding_x = int((x2 - x1) * 0.15)
    padding_y = int((y2 - y1) * 0.15)

    x1 = max(0, x1 - padding_x)
    y1 = max(0, y1 - padding_y)

    x2 = min(w - 1, x2 + padding_x)
    y2 = min(h - 1, y2 + padding_y)

    crop = frame[y1:y2, x1:x2]

    if crop.size == 0:
        return None

    crop_rgb = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=crop_rgb
    )

    result = landmarker.detect_for_video(
        mp_image,
        timestamp_ms
    )

    if not result.pose_landmarks:
        return None

    landmarks = result.pose_landmarks[0]

    crop_w = max(1, x2 - x1)
    crop_h = max(1, y2 - y1)

    points = {}

    for idx, lm in enumerate(landmarks):

        px = x1 + lm.x * crop_w
        py = y1 + lm.y * crop_h

        visibility = getattr(
            lm,
            "visibility",
            1.0
        )

        points[idx] = {
            "xy": (px, py),
            "visibility": visibility
        }

    return points


# ============================================================
# LANDMARK HELPER
# ============================================================

def get_point(points, index):

    if points is None:
        return None

    if index not in points:
        return None

    item = points[index]

    if item["visibility"] < MIN_POSE_VISIBILITY:
        return None

    return item["xy"]


# ============================================================
# BOWLING METRICS
# ============================================================

def calculate_metrics(points, frame_width, frame_height):

    nose = get_point(points, NOSE)

    ls = get_point(points, LEFT_SHOULDER)
    rs = get_point(points, RIGHT_SHOULDER)

    le = get_point(points, LEFT_ELBOW)
    re = get_point(points, RIGHT_ELBOW)

    lw = get_point(points, LEFT_WRIST)
    rw = get_point(points, RIGHT_WRIST)

    lh = get_point(points, LEFT_HIP)
    rh = get_point(points, RIGHT_HIP)

    lk = get_point(points, LEFT_KNEE)
    rk = get_point(points, RIGHT_KNEE)

    la = get_point(points, LEFT_ANKLE)
    ra = get_point(points, RIGHT_ANKLE)

    left_knee_angle = angle_3_points(
        lh,
        lk,
        la
    )

    right_knee_angle = angle_3_points(
        rh,
        rk,
        ra
    )

    left_hip_angle = angle_3_points(
        ls,
        lh,
        lk
    )

    right_hip_angle = angle_3_points(
        rs,
        rh,
        rk
    )

    left_elbow_angle = angle_3_points(
        ls,
        le,
        lw
    )

    right_elbow_angle = angle_3_points(
        rs,
        re,
        rw
    )

    shoulder_center = midpoint(
        ls,
        rs
    )

    hip_center = midpoint(
        lh,
        rh
    )

    body_height = None

    if nose is not None and la is not None:
        body_height = distance(
            nose,
            la
        )

    elif nose is not None and ra is not None:
        body_height = distance(
            nose,
            ra
        )

    if body_height is None:
        body_height = frame_height * 0.5

    # --------------------------------------------------------
    # HEAD POSITION
    # --------------------------------------------------------

    head_hip_offset = None

    if nose is not None and hip_center is not None:

        head_hip_offset = (
            nose[0] - hip_center[0]
        ) / max(body_height, 1)

    # --------------------------------------------------------
    # SHOULDER / HIP ALIGNMENT
    # --------------------------------------------------------

    shoulder_angle = None

    if ls is not None and rs is not None:

        shoulder_angle = math.degrees(
            math.atan2(
                rs[1] - ls[1],
                rs[0] - ls[0]
            )
        )

    hip_angle = None

    if lh is not None and rh is not None:

        hip_angle = math.degrees(
            math.atan2(
                rh[1] - lh[1],
                rh[0] - lh[0]
            )
        )

    # --------------------------------------------------------
    # SHOULDER-HIP SEPARATION PROXY
    # --------------------------------------------------------

    separation = None

    if shoulder_angle is not None and hip_angle is not None:

        separation = abs(
            shoulder_angle - hip_angle
        )

        if separation > 180:
            separation = 360 - separation

    # --------------------------------------------------------
    # ANKLE / GROUND POSITION
    # --------------------------------------------------------

    ankle_y_values = []

    if la is not None:
        ankle_y_values.append(la[1])

    if ra is not None:
        ankle_y_values.append(ra[1])

    lowest_ankle_y = None

    if ankle_y_values:
        lowest_ankle_y = max(
            ankle_y_values
        )

    # --------------------------------------------------------
    # BODY CENTER
    # --------------------------------------------------------

    body_center = None

    if hip_center is not None:
        body_center = hip_center

    # --------------------------------------------------------
    # ARM EXTENSION
    # --------------------------------------------------------

    elbow_values = [
        left_elbow_angle,
        right_elbow_angle
    ]

    valid_elbows = [
        x for x in elbow_values
        if x is not None
    ]

    max_elbow_angle = None

    if valid_elbows:
        max_elbow_angle = max(
            valid_elbows
        )

    metrics = {

        "left_knee_angle": safe_round(
            left_knee_angle
        ),

        "right_knee_angle": safe_round(
            right_knee_angle
        ),

        "left_hip_angle": safe_round(
            left_hip_angle
        ),

        "right_hip_angle": safe_round(
            right_hip_angle
        ),

        "left_elbow_angle": safe_round(
            left_elbow_angle
        ),

        "right_elbow_angle": safe_round(
            right_elbow_angle
        ),

        "shoulder_angle": safe_round(
            shoulder_angle
        ),

        "hip_angle": safe_round(
            hip_angle
        ),

        "shoulder_hip_separation": safe_round(
            separation
        ),

        "head_hip_offset": safe_round(
            head_hip_offset,
            3
        ),

        "body_height_pixels": safe_round(
            body_height,
            1
        ),

        "lowest_ankle_y": safe_round(
            lowest_ankle_y,
            1
        ),

        "max_elbow_angle": safe_round(
            max_elbow_angle
        ),

        "body_center": body_center
    }

    return metrics


# ============================================================
# PHASE DETECTION
# ============================================================

def detect_phases(history):

    if len(history) < 8:
        return "RUN-UP"

    current = history[-1]

    valid = [
        x for x in history
        if x.get("body_center") is not None
    ]

    if len(valid) < 8:
        return "RUN-UP"

    centers_y = [
        x["body_center"][1]
        for x in valid
    ]

    wrist_y = []

    for x in valid:

        value = x.get("wrist_y")

        if value is not None:
            wrist_y.append(value)

    if not wrist_y:
        return "RUN-UP"

    # --------------------------------------------------------
    # Movement derivatives
    # --------------------------------------------------------

    recent = valid[-6:]

    if len(recent) >= 3:

        y1 = recent[-3]["body_center"][1]
        y2 = recent[-1]["body_center"][1]

        movement = abs(y2 - y1)

    else:
        movement = 0

    # --------------------------------------------------------
    # Detect largest vertical compression
    # --------------------------------------------------------

    min_center_y = min(
        centers_y
    )

    max_center_y = max(
        centers_y
    )

    current_y = current["body_center"][1]

    vertical_range = max_center_y - min_center_y

    if vertical_range < 10:
        vertical_range = 10

    normalized = (
        current_y - min_center_y
    ) / vertical_range

    # --------------------------------------------------------
    # Wrist relative to shoulder
    # --------------------------------------------------------

    wrist_value = current.get(
        "wrist_y"
    )

    shoulder_value = current.get(
        "shoulder_y"
    )

    wrist_near_head = False

    if wrist_value is not None and shoulder_value is not None:

        if abs(
            wrist_value - shoulder_value
        ) < current["body_height"] * 0.30:

            wrist_near_head = True

    # --------------------------------------------------------
    # Heuristic phase logic
    # --------------------------------------------------------

    frame_index = current["frame"]

    total_frames = history[-1]["frame"]

    # Early movement
    if frame_index < 10:
        return "RUN-UP"

    # High movement + wrist near upper body
    if wrist_near_head and movement > 8:

        return "RELEASE"

    # Very low body position can correspond to contact/loading
    if normalized > 0.70:

        if movement > 4:
            return "FFC"

    if normalized > 0.55:

        return "BFC"

    # After strong release movement
    if len(history) >= 12:

        previous = history[-10]

        previous_y = previous["body_center"][1]

        if abs(current_y - previous_y) > 20:

            return "FOLLOW-THROUGH"

    return "RUN-UP"


# ============================================================
# DRAW SKELETON
# ============================================================

def draw_skeleton(frame, points):

    if points is None:
        return

    # --------------------------------------------------------
    # Bones
    # --------------------------------------------------------

    for a, b in BODY_CONNECTIONS:

        pa = get_point(
            points,
            a
        )

        pb = get_point(
            points,
            b
        )

        if pa is None or pb is None:
            continue

        cv2.line(
            frame,
            (
                int(pa[0]),
                int(pa[1])
            ),
            (
                int(pb[0]),
                int(pb[1])
            ),
            (40, 220, 90),
            LINE_THICKNESS,
            cv2.LINE_AA
        )

    # --------------------------------------------------------
    # Small joints
    # --------------------------------------------------------

    for idx in [

        LEFT_SHOULDER,
        RIGHT_SHOULDER,

        LEFT_ELBOW,
        RIGHT_ELBOW,

        LEFT_WRIST,
        RIGHT_WRIST,

        LEFT_HIP,
        RIGHT_HIP,

        LEFT_KNEE,
        RIGHT_KNEE,

        LEFT_ANKLE,
        RIGHT_ANKLE,

        LEFT_HEEL,
        RIGHT_HEEL,

        LEFT_FOOT,
        RIGHT_FOOT

    ]:

        point = get_point(
            points,
            idx
        )

        if point is None:
            continue

        cv2.circle(
            frame,
            (
                int(point[0]),
                int(point[1])
            ),
            JOINT_RADIUS,
            (0, 220, 255),
            -1,
            cv2.LINE_AA
        )


# ============================================================
# DRAW ANGLE
# ============================================================

def draw_angle_text(
    frame,
    text,
    point,
    offset=(10, -10)
):

    if point is None:
        return

    x = int(point[0] + offset[0])
    y = int(point[1] + offset[1])

    cv2.putText(
        frame,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )


# ============================================================
# DRAW BIOMECHANICS
# ============================================================

def draw_measurements(
    frame,
    points,
    metrics
):

    lk = get_point(
        points,
        LEFT_KNEE
    )

    rk = get_point(
        points,
        RIGHT_KNEE
    )

    lh = get_point(
        points,
        LEFT_HIP
    )

    rh = get_point(
        points,
        RIGHT_HIP
    )

    if metrics["left_knee_angle"] is not None:
        draw_angle_text(
            frame,
            f"L Knee {metrics['left_knee_angle']} deg",
            lk
        )

    if metrics["right_knee_angle"] is not None:
        draw_angle_text(
            frame,
            f"R Knee {metrics['right_knee_angle']} deg",
            rk
        )

    if metrics["shoulder_hip_separation"] is not None:

        text = (
            f"S-H Sep "
            f"{metrics['shoulder_hip_separation']} deg"
        )

        draw_angle_text(
            frame,
            text,
            lh if lh is not None else rh,
            (10, 30)
        )


# ============================================================
# PHASE PANEL
# ============================================================

def draw_panel(
    frame,
    view_name,
    phase,
    metrics,
    target_locked
):

    h, w = frame.shape[:2]

    panel_h = 185

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (0, 0),
        (w, panel_h),
        (0, 0, 0),
        -1
    )

    frame[:] = cv2.addWeighted(
        overlay,
        0.72,
        frame,
        0.28,
        0
    )

    cv2.putText(
        frame,
        "CRICKETIQ AI",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (0, 220, 255),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        frame,
        f"{view_name} VIEW",
        (20, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        frame,
        f"PHASE: {phase}",
        (20, 103),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (0, 255, 180),
        2,
        cv2.LINE_AA
    )

    lock_text = (
        "TARGET BOWLER LOCKED"
        if target_locked
        else "SEARCHING BOWLER"
    )

    cv2.putText(
        frame,
        lock_text,
        (20, 136),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    knee_values = []

    if metrics.get("left_knee_angle") is not None:
        knee_values.append(
            metrics["left_knee_angle"]
        )

    if metrics.get("right_knee_angle") is not None:
        knee_values.append(
            metrics["right_knee_angle"]
        )

    if knee_values:

        knee_text = (
            "Knee: "
            + " / ".join(
                str(x)
                for x in knee_values
            )
            + " deg"
        )

        cv2.putText(
            frame,
            knee_text,
            (20, 169),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )


# ============================================================
# TARGET BOX
# ============================================================

def draw_target_box(
    frame,
    bbox
):

    if bbox is None:
        return

    x1, y1, x2, y2 = bbox

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (255, 170, 0),
        2
    )

    cv2.putText(
        frame,
        "TARGET BOWLER",
        (x1, max(30, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 190, 0),
        2,
        cv2.LINE_AA
    )


# ============================================================
# CSV
# ============================================================

CSV_FIELDS = [

    "frame",
    "time_sec",
    "phase",

    "left_knee_angle",
    "right_knee_angle",

    "left_hip_angle",
    "right_hip_angle",

    "left_elbow_angle",
    "right_elbow_angle",

    "shoulder_angle",
    "hip_angle",

    "shoulder_hip_separation",

    "head_hip_offset",

    "body_height_pixels",

    "body_center_x",
    "body_center_y",

    "wrist_y",
    "shoulder_y",

]


def save_csv(
    filename,
    rows
):

    with open(
        filename,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=CSV_FIELDS
        )

        writer.writeheader()

        for row in rows:
            writer.writerow(row)


# ============================================================
# PROCESS ONE VIEW
# ============================================================

def process_view(
    view_name,
    video_path,
    output_path,
    csv_path,
    yolo_model
):

    if not os.path.exists(video_path):

        print(
            f"\n[SKIP] {view_name}: "
            f"{video_path} not found."
        )

        return

    print("\n" + "=" * 60)

    print(
        f"PROCESSING {view_name} VIEW"
    )

    print("=" * 60)

    cap = cv2.VideoCapture(
        video_path
    )

    if not cap.isOpened():

        print(
            f"[ERROR] Cannot open {video_path}"
        )

        return

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    if fps <= 0:
        fps = 30.0

    width = int(
        cap.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    height = int(
        cap.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )

    total_frames = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    fourcc = cv2.VideoWriter_fourcc(
        *"mp4v"
    )

    writer = cv2.VideoWriter(
        output_path,
        fourcc,
        fps,
        (width, height)
    )

    landmarker = create_pose_landmarker()

    previous_center = None

    history = []

    csv_rows = []

    frame_index = 0

    last_pose = None

    detected_frames = 0

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_index += 1

        timestamp_ms = int(
            frame_index * 1000 / fps
        )

        # ----------------------------------------------------
        # YOLO TARGET
        # ----------------------------------------------------

        bbox, center = get_yolo_target(
            yolo_model,
            frame,
            previous_center
        )

        target_locked = bbox is not None

        if center is not None:
            previous_center = center

        # ----------------------------------------------------
        # POSE
        # ----------------------------------------------------

        pose = None

        if bbox is not None:

            pose = extract_pose(
                landmarker,
                frame,
                bbox,
                timestamp_ms
            )

        if pose is not None:

            last_pose = pose

            detected_frames += 1

        else:

            pose = last_pose

        # ----------------------------------------------------
        # METRICS
        # ----------------------------------------------------

        if pose is not None:

            metrics = calculate_metrics(
                pose,
                width,
                height
            )

            body_center = metrics.get(
                "body_center"
            )

            # Get wrist midpoint
            lw = get_point(
                pose,
                LEFT_WRIST
            )

            rw = get_point(
                pose,
                RIGHT_WRIST
            )

            wrist_center = midpoint(
                lw,
                rw
            )

            # Shoulder midpoint
            ls = get_point(
                pose,
                LEFT_SHOULDER
            )

            rs = get_point(
                pose,
                RIGHT_SHOULDER
            )

            shoulder_center = midpoint(
                ls,
                rs
            )

            current_record = {
                "frame": frame_index,
                "body_center": body_center,
                "wrist_y": (
                    wrist_center[1]
                    if wrist_center is not None
                    else None
                ),
                "shoulder_y": (
                    shoulder_center[1]
                    if shoulder_center is not None
                    else None
                ),
                "body_height": metrics[
                    "body_height_pixels"
                ] or height * 0.5,
            }

            history.append(
                current_record
            )

            # Keep history manageable
            if len(history) > 45:
                history.pop(0)

            phase = detect_phases(
                history
            )

        else:

            metrics = {
                "left_knee_angle": None,
                "right_knee_angle": None,
                "left_hip_angle": None,
                "right_hip_angle": None,
                "left_elbow_angle": None,
                "right_elbow_angle": None,
                "shoulder_angle": None,
                "hip_angle": None,
                "shoulder_hip_separation": None,
                "head_hip_offset": None,
                "body_height_pixels": None,
                "body_center": None,
            }

            phase = "POSE SEARCH"

        # ----------------------------------------------------
        # DRAW
        # ----------------------------------------------------

        draw_target_box(
            frame,
            bbox
        )

        if pose is not None:

            draw_skeleton(
                frame,
                pose
            )

            draw_measurements(
                frame,
                pose,
                metrics
            )

        draw_panel(
            frame,
            view_name,
            phase,
            metrics,
            target_locked
        )

        # ----------------------------------------------------
        # CSV
        # ----------------------------------------------------

        body_center = metrics.get(
            "body_center"
        )

        row = {

            "frame": frame_index,

            "time_sec": round(
                frame_index / fps,
                3
            ),

            "phase": phase,

            "left_knee_angle":
                metrics.get(
                    "left_knee_angle"
                ),

            "right_knee_angle":
                metrics.get(
                    "right_knee_angle"
                ),

            "left_hip_angle":
                metrics.get(
                    "left_hip_angle"
                ),

            "right_hip_angle":
                metrics.get(
                    "right_hip_angle"
                ),

            "left_elbow_angle":
                metrics.get(
                    "left_elbow_angle"
                ),

            "right_elbow_angle":
                metrics.get(
                    "right_elbow_angle"
                ),

            "shoulder_angle":
                metrics.get(
                    "shoulder_angle"
                ),

            "hip_angle":
                metrics.get(
                    "hip_angle"
                ),

            "shoulder_hip_separation":
                metrics.get(
                    "shoulder_hip_separation"
                ),

            "head_hip_offset":
                metrics.get(
                    "head_hip_offset"
                ),

            "body_height_pixels":
                metrics.get(
                    "body_height_pixels"
                ),

            "body_center_x":
                body_center[0]
                if body_center is not None
                else None,

            "body_center_y":
                body_center[1]
                if body_center is not None
                else None,

            "wrist_y":
                history[-1]["wrist_y"]
                if history
                else None,

            "shoulder_y":
                history[-1]["shoulder_y"]
                if history
                else None,

        }

        csv_rows.append(row)

        writer.write(frame)

        # ----------------------------------------------------
        # TERMINAL PROGRESS
        # ----------------------------------------------------

        if frame_index % 30 == 0:

            percent = (
                frame_index /
                max(total_frames, 1)
            ) * 100

            print(
                f"{view_name}: "
                f"{frame_index}/{total_frames} "
                f"({percent:.1f}%) "
                f"| Phase: {phase}"
            )

    cap.release()

    writer.release()

    landmarker.close()

    save_csv(
        csv_path,
        csv_rows
    )

    print(
        f"\nCompleted {view_name}"
    )

    print(
        f"Frames: {frame_index}"
    )

    print(
        f"Pose detections: {detected_frames}"
    )

    print(
        f"Video saved: {output_path}"
    )

    print(
        f"CSV saved: {csv_path}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 65)
    print("        CRICKETIQ AI - BOWLING BIOMECHANICS")
    print("                 4 VIEW ANALYZER")
    print("=" * 65)

    print(
        "\nStarting YOLO + MediaPipe biomechanics pipeline..."
    )

    yolo_model = YOLO(
        YOLO_MODEL
    )

    for view_name in [

        "FRONT",
        "RIGHT",
        "LEFT",
        "REAR"

    ]:

        process_view(

            view_name,

            VIDEO_FILES[view_name],

            OUTPUT_FILES[view_name],

            CSV_FILES[view_name],

            yolo_model

        )

    print("\n")
    print("=" * 65)

    print(
        "4-VIEW BOWLING BIOMECHANICS ANALYSIS COMPLETED"
    )

    print("=" * 65)

    print("\nGenerated videos:")

    for filename in OUTPUT_FILES.values():
        print(
            f"  - {filename}"
        )

    print("\nGenerated measurement files:")

    for filename in CSV_FILES.values():
        print(
            f"  - {filename}"
        )

    print("\nNext stage:")
    print(
        "360-degree combined biomechanics dashboard"
    )


if __name__ == "__main__":
    main()