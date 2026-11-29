import cv2
import math
import os
import glob
import numpy as np

import mediapipe as mp


# ============================================================
# CONFIG
# ============================================================

OUTPUT_VIDEO = "analyzed_bowling.mp4"

# Automatically find the newest MP4 input video,
# while ignoring our generated output.
VIDEO_EXTENSIONS = ["*.mp4", "*.MP4", "*.mov", "*.MOV", "*.avi", "*.AVI", "*.mkv", "*.MKV"]

IGNORE_FILES = {
    "analyzed_bowling.mp4",
    "output.mp4",
}


# ============================================================
# FIND INPUT VIDEO
# ============================================================

def find_input_video():
    candidates = []

    for ext in VIDEO_EXTENSIONS:
        candidates.extend(glob.glob(ext))

    candidates = [
        f for f in candidates
        if os.path.basename(f).lower() not in
        {x.lower() for x in IGNORE_FILES}
    ]

    if not candidates:
        raise FileNotFoundError(
            "No input cricket video found in the project folder."
        )

    # Prefer prmbow3 if present
    preferred = [
        f for f in candidates
        if os.path.splitext(os.path.basename(f))[0].lower() == "prmbow3"
    ]

    if preferred:
        return preferred[0]

    # Otherwise newest video
    candidates.sort(key=os.path.getmtime, reverse=True)
    return candidates[0]


# ============================================================
# FIND MEDIAPIPE MODEL
# ============================================================

def find_pose_model():
    possible_models = [
        "pose_landmarker_heavy.task",
        "pose_landmarker.task",
    ]

    for model in possible_models:
        if os.path.exists(model):
            return model

    raise FileNotFoundError(
        "MediaPipe pose model not found.\n"
        "Put pose_landmarker.task in the project folder."
    )


# ============================================================
# LANDMARK INDEX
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


# ============================================================
# BASIC FUNCTIONS
# ============================================================

def point(landmark, width, height):
    return np.array(
        [
            landmark.x * width,
            landmark.y * height
        ],
        dtype=np.float32
    )


def distance(a, b):
    return float(np.linalg.norm(a - b))


def angle_3_points(a, b, c):
    """
    Angle ABC
    """
    ba = a - b
    bc = c - b

    denom = np.linalg.norm(ba) * np.linalg.norm(bc)

    if denom < 1e-8:
        return None

    cos_angle = np.dot(ba, bc) / denom
    cos_angle = np.clip(cos_angle, -1.0, 1.0)

    return math.degrees(math.acos(cos_angle))


def midpoint(a, b):
    return (a + b) / 2.0


def clamp(value, low, high):
    return max(low, min(high, value))


# ============================================================
# POSE QUALITY
# ============================================================

def pose_quality(landmarks, width, height):
    important = [
        NOSE,
        LEFT_SHOULDER,
        RIGHT_SHOULDER,
        LEFT_HIP,
        RIGHT_HIP,
        LEFT_KNEE,
        RIGHT_KNEE,
        LEFT_ANKLE,
        RIGHT_ANKLE,
    ]

    visible = 0

    for idx in important:
        lm = landmarks[idx]

        if getattr(lm, "visibility", 1.0) > 0.35:
            visible += 1

    return visible / len(important)


# ============================================================
# PERSON CENTER / SIZE
# ============================================================

def pose_bbox(landmarks, width, height):
    xs = []
    ys = []

    for lm in landmarks:
        if getattr(lm, "visibility", 1.0) > 0.25:
            xs.append(lm.x * width)
            ys.append(lm.y * height)

    if not xs:
        return None

    x1 = int(clamp(min(xs), 0, width - 1))
    y1 = int(clamp(min(ys), 0, height - 1))
    x2 = int(clamp(max(xs), 0, width - 1))
    y2 = int(clamp(max(ys), 0, height - 1))

    return x1, y1, x2, y2


def bbox_center(bbox):
    x1, y1, x2, y2 = bbox
    return np.array(
        [(x1 + x2) / 2.0, (y1 + y2) / 2.0],
        dtype=np.float32
    )


def bbox_area(bbox):
    x1, y1, x2, y2 = bbox
    return max(1, x2 - x1) * max(1, y2 - y1)


# ============================================================
# DRAW SKELETON
# ============================================================

CONNECTIONS = [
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

    (LEFT_ANKLE, 31),
    (RIGHT_ANKLE, 32),
]


def draw_skeleton(frame, landmarks):
    h, w = frame.shape[:2]

    for a_idx, b_idx in CONNECTIONS:

        if a_idx >= len(landmarks) or b_idx >= len(landmarks):
            continue

        a = landmarks[a_idx]
        b = landmarks[b_idx]

        if (
            getattr(a, "visibility", 1.0) < 0.25
            or getattr(b, "visibility", 1.0) < 0.25
        ):
            continue

        pa = point(a, w, h)
        pb = point(b, w, h)

        cv2.line(
            frame,
            tuple(pa.astype(int)),
            tuple(pb.astype(int)),
            (0, 255, 255),
            2,
            cv2.LINE_AA
        )

    # joints
    for lm in landmarks:
        if getattr(lm, "visibility", 1.0) < 0.25:
            continue

        p = point(lm, w, h)

        cv2.circle(
            frame,
            tuple(p.astype(int)),
            4,
            (255, 255, 255),
            -1,
            cv2.LINE_AA
        )


# ============================================================
# MEASUREMENTS
# ============================================================

def calculate_measurements(landmarks, width, height):

    pts = {}

    for idx in [
        NOSE,
        LEFT_SHOULDER,
        RIGHT_SHOULDER,
        LEFT_HIP,
        RIGHT_HIP,
        LEFT_KNEE,
        RIGHT_KNEE,
        LEFT_ANKLE,
        RIGHT_ANKLE,
    ]:
        pts[idx] = point(landmarks[idx], width, height)

    left_knee = angle_3_points(
        pts[LEFT_HIP],
        pts[LEFT_KNEE],
        pts[LEFT_ANKLE]
    )

    right_knee = angle_3_points(
        pts[RIGHT_HIP],
        pts[RIGHT_KNEE],
        pts[RIGHT_ANKLE]
    )

    left_hip = angle_3_points(
        pts[LEFT_SHOULDER],
        pts[LEFT_HIP],
        pts[LEFT_KNEE]
    )

    right_hip = angle_3_points(
        pts[RIGHT_SHOULDER],
        pts[RIGHT_HIP],
        pts[RIGHT_KNEE]
    )

    shoulder_mid = midpoint(
        pts[LEFT_SHOULDER],
        pts[RIGHT_SHOULDER]
    )

    hip_mid = midpoint(
        pts[LEFT_HIP],
        pts[RIGHT_HIP]
    )

    # Trunk angle relative to vertical
    trunk_vector = shoulder_mid - hip_mid

    if np.linalg.norm(trunk_vector) > 1e-8:
        trunk_angle = math.degrees(
            math.atan2(
                abs(trunk_vector[0]),
                abs(trunk_vector[1])
            )
        )
    else:
        trunk_angle = None

    # Shoulder rotation in image plane
    shoulder_vector = (
        pts[RIGHT_SHOULDER] -
        pts[LEFT_SHOULDER]
    )

    shoulder_angle = math.degrees(
        math.atan2(
            shoulder_vector[1],
            shoulder_vector[0]
        )
    )

    # Hip rotation in image plane
    hip_vector = (
        pts[RIGHT_HIP] -
        pts[LEFT_HIP]
    )

    hip_angle = math.degrees(
        math.atan2(
            hip_vector[1],
            hip_vector[0]
        )
    )

    # Approximate hip-shoulder separation
    separation = abs(
        shoulder_angle - hip_angle
    )

    if separation > 180:
        separation = 360 - separation

    return {
        "left_knee": left_knee,
        "right_knee": right_knee,
        "left_hip": left_hip,
        "right_hip": right_hip,
        "trunk_angle": trunk_angle,
        "shoulder_angle": shoulder_angle,
        "hip_angle": hip_angle,
        "hip_shoulder_separation": separation,
    }


# ============================================================
# DRAW ANGLE
# ============================================================

def draw_angle(
    frame,
    a,
    b,
    c,
    value,
    label
):

    if value is None:
        return

    cv2.line(
        frame,
        tuple(a.astype(int)),
        tuple(b.astype(int)),
        (255, 200, 0),
        2
    )

    cv2.line(
        frame,
        tuple(c.astype(int)),
        tuple(b.astype(int)),
        (255, 200, 0),
        2
    )

    text = f"{label}: {value:.1f} deg"

    tx = int(b[0] + 8)
    ty = int(b[1] - 8)

    cv2.putText(
        frame,
        text,
        (tx, ty),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )


# ============================================================
# TRACK SINGLE PERSON
# ============================================================

class SinglePersonTracker:

    def __init__(self):
        self.locked = False
        self.last_center = None
        self.last_bbox = None
        self.lost_frames = 0

    def choose_initial(self, candidates, frame_width, frame_height):

        if not candidates:
            return None

        frame_center = np.array(
            [frame_width / 2, frame_height / 2],
            dtype=np.float32
        )

        best = None
        best_score = -999999

        for candidate in candidates:

            bbox = candidate["bbox"]
            center = bbox_center(bbox)
            area = bbox_area(bbox)

            center_distance = distance(
                center,
                frame_center
            )

            # Prefer a reasonably large person near the centre.
            center_score = 1.0 - (
                center_distance /
                max(frame_width, frame_height)
            )

            score = (
                area * 0.65 +
                center_score * area * 0.35
            )

            if score > best_score:
                best_score = score
                best = candidate

        if best is not None:
            self.locked = True
            self.last_center = bbox_center(best["bbox"])
            self.last_bbox = best["bbox"]

        return best

    def choose_next(self, candidates, frame_width, frame_height):

        if not candidates:
            self.lost_frames += 1
            return None

        if not self.locked or self.last_center is None:
            return self.choose_initial(
                candidates,
                frame_width,
                frame_height
            )

        best = None
        best_score = -999999

        for candidate in candidates:

            bbox = candidate["bbox"]
            center = bbox_center(bbox)

            movement_distance = distance(
                center,
                self.last_center
            )

            previous_area = (
                bbox_area(self.last_bbox)
                if self.last_bbox is not None
                else bbox_area(bbox)
            )

            current_area = bbox_area(bbox)

            area_ratio = (
                min(previous_area, current_area) /
                max(previous_area, current_area)
            )

            # Strong preference for continuity.
            movement_score = math.exp(
                -movement_distance /
                max(frame_width * 0.15, 1)
            )

            score = (
                movement_score * 0.75 +
                area_ratio * 0.25
            )

            # Hard penalty for jumping very far.
            if movement_distance > frame_width * 0.35:
                score *= 0.15

            if score > best_score:
                best_score = score
                best = candidate

        if best is not None:
            self.last_center = bbox_center(best["bbox"])
            self.last_bbox = best["bbox"]
            self.lost_frames = 0

        return best


# ============================================================
# PHASE DETECTION
# ============================================================

class BowlingPhaseDetector:

    def __init__(self):

        self.prev_wrist_y = None
        self.prev_ankle_y = None

        self.max_knee = None
        self.min_knee = None

        self.phase = "RUN-UP"

    def update(self, measurements, landmarks, height):

        right_wrist = landmarks[RIGHT_WRIST]
        left_wrist = landmarks[LEFT_WRIST]

        wrist_y = (
            (right_wrist.y + left_wrist.y) /
            2.0
        ) * height

        right_ankle = landmarks[RIGHT_ANKLE]
        left_ankle = landmarks[LEFT_ANKLE]

        ankle_y = (
            (right_ankle.y + left_ankle.y) /
            2.0
        ) * height

        knee_values = [
            measurements["left_knee"],
            measurements["right_knee"]
        ]

        knee_values = [
            x for x in knee_values
            if x is not None
        ]

        knee = (
            sum(knee_values) / len(knee_values)
            if knee_values
            else None
        )

        if self.max_knee is None and knee is not None:
            self.max_knee = knee

        if self.min_knee is None and knee is not None:
            self.min_knee = knee

        if knee is not None:
            self.max_knee = max(self.max_knee, knee)
            self.min_knee = min(self.min_knee, knee)

        # Simple phase logic.
        # This is intentionally conservative because exact bowling
        # phase detection needs more temporal training data.

        if self.prev_wrist_y is not None:

            wrist_up = wrist_y < self.prev_wrist_y - 4
            wrist_down = wrist_y > self.prev_wrist_y + 4

            if wrist_up:
                self.phase = "ARM / DELIVERY"

            elif wrist_down and self.phase == "ARM / DELIVERY":
                self.phase = "RELEASE / FOLLOW-THROUGH"

        self.prev_wrist_y = wrist_y
        self.prev_ankle_y = ankle_y

        return self.phase


# ============================================================
# TEXT PANEL
# ============================================================

def draw_panel(frame, measurements, phase):

    x = 20
    y = 35

    lines = [
        "CricketIQ AI",
        f"Phase: {phase}",
        "",
    ]

    lk = measurements.get("left_knee")
    rk = measurements.get("right_knee")
    lh = measurements.get("left_hip")
    rh = measurements.get("right_hip")
    trunk = measurements.get("trunk_angle")
    sep = measurements.get("hip_shoulder_separation")

    if lk is not None:
        lines.append(f"Left Knee: {lk:.1f} deg")

    if rk is not None:
        lines.append(f"Right Knee: {rk:.1f} deg")

    if lh is not None:
        lines.append(f"Left Hip: {lh:.1f} deg")

    if rh is not None:
        lines.append(f"Right Hip: {rh:.1f} deg")

    if trunk is not None:
        lines.append(f"Trunk Lean: {trunk:.1f} deg")

    if sep is not None:
        lines.append(
            f"Hip-Shoulder Sep: {sep:.1f} deg"
        )

    panel_height = 38 + len(lines) * 25

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (10, 10),
        (390, panel_height),
        (0, 0, 0),
        -1
    )

    frame[:] = cv2.addWeighted(
        overlay,
        0.60,
        frame,
        0.40,
        0
    )

    current_y = y

    for i, text in enumerate(lines):

        font_scale = 0.65 if i == 0 else 0.52

        cv2.putText(
            frame,
            text,
            (x, current_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        current_y += 25


# ============================================================
# MAIN ANALYSIS
# ============================================================

def analyze_video(input_video=None):

    if input_video is None:
        input_video = find_input_video()

    model_path = find_pose_model()

    print()
    print("==========================================")
    print(" CricketIQ AI - Bowling Biomechanics")
    print("==========================================")
    print(f"Input video : {input_video}")
    print(f"Pose model  : {model_path}")
    print(f"Output      : {OUTPUT_VIDEO}")
    print()

    cap = cv2.VideoCapture(input_video)

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open video: {input_video}"
        )

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30.0

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    print(f"Resolution  : {width} x {height}")
    print(f"FPS         : {fps:.2f}")
    print(f"Frames      : {total_frames}")
    print()

    # MP4 writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        OUTPUT_VIDEO,
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError(
            "Could not create output video."
        )

    # MediaPipe
    BaseOptions = mp.tasks.BaseOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=model_path
        ),
        running_mode=VisionRunningMode.VIDEO,
        num_poses=3,
        min_pose_detection_confidence=0.45,
        min_pose_presence_confidence=0.45,
        min_tracking_confidence=0.45,
    )

    tracker = SinglePersonTracker()
    phase_detector = BowlingPhaseDetector()

    frame_number = 0

    last_measurements = None
    last_phase = "RUN-UP"

    with mp.tasks.vision.PoseLandmarker.create_from_options(
        options
    ) as landmarker:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame_number += 1

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp_ms = int(
                frame_number * 1000 / fps
            )

            result = landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

            candidates = []

            if result.pose_landmarks:

                for landmarks in result.pose_landmarks:

                    quality = pose_quality(
                        landmarks,
                        width,
                        height
                    )

                    bbox = pose_bbox(
                        landmarks,
                        width,
                        height
                    )

                    if bbox is None:
                        continue

                    if quality < 0.40:
                        continue

                    candidates.append({
                        "landmarks": landmarks,
                        "bbox": bbox,
                        "quality": quality,
                    })

            selected = tracker.choose_next(
                candidates,
                width,
                height
            )

            # ------------------------------------------------
            # DRAW ONLY SELECTED PERSON
            # ------------------------------------------------

            if selected is not None:

                landmarks = selected["landmarks"]

                draw_skeleton(
                    frame,
                    landmarks
                )

                measurements = calculate_measurements(
                    landmarks,
                    width,
                    height
                )

                phase = phase_detector.update(
                    measurements,
                    landmarks,
                    height
                )

                last_measurements = measurements
                last_phase = phase

                # Bounding box around selected bowler
                x1, y1, x2, y2 = selected["bbox"]

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    "TARGET BOWLER",
                    (x1, max(25, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )

                # --------------------------------------------
                # LIVE KNEE ANGLES
                # --------------------------------------------

                pts = {}

                for idx in [
                    LEFT_HIP,
                    LEFT_KNEE,
                    LEFT_ANKLE,
                    RIGHT_HIP,
                    RIGHT_KNEE,
                    RIGHT_ANKLE,
                ]:
                    pts[idx] = point(
                        landmarks[idx],
                        width,
                        height
                    )

                draw_angle(
                    frame,
                    pts[LEFT_HIP],
                    pts[LEFT_KNEE],
                    pts[LEFT_ANKLE],
                    measurements["left_knee"],
                    "L Knee"
                )

                draw_angle(
                    frame,
                    pts[RIGHT_HIP],
                    pts[RIGHT_KNEE],
                    pts[RIGHT_ANKLE],
                    measurements["right_knee"],
                    "R Knee"
                )

                draw_panel(
                    frame,
                    measurements,
                    phase
                )

            else:

                # If the target disappears, DON'T switch to
                # another random person.
                cv2.putText(
                    frame,
                    "TARGET BOWLER NOT DETECTED",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )

                if last_measurements is not None:
                    draw_panel(
                        frame,
                        last_measurements,
                        last_phase
                    )

            # Frame counter
            cv2.putText(
                frame,
                f"Frame: {frame_number}/{total_frames}",
                (width - 250, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

            writer.write(frame)

            if frame_number % 30 == 0:
                print(
                    f"Processing: "
                    f"{frame_number}/{total_frames}"
                )

    cap.release()
    writer.release()

    print()
    print("==========================================")
    print(" ANALYSIS COMPLETED")
    print("==========================================")
    print(f"Output video: {OUTPUT_VIDEO}")
    print()


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    analyze_video()