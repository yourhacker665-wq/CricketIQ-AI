import cv2
import os
import math
import csv
import mediapipe as mp
from ultralytics import YOLO


# ============================================================
# CricketIQ AI
# 360° Bowling Technique Analyzer
# YOLO + MediaPipe + Technique Feedback
# ============================================================

VIDEO_FILES = {
    "FRONT": "front.mp4",
    "RIGHT SIDE": "right.mp4",
    "LEFT SIDE": "left.mp4",
    "REAR": "rear.mp4",
}

OUTPUT_FILES = {
    "FRONT": "technique_front.mp4",
    "RIGHT SIDE": "technique_right.mp4",
    "LEFT SIDE": "technique_left.mp4",
    "REAR": "technique_rear.mp4",
}

CSV_FILES = {
    "FRONT": "technique_front.csv",
    "RIGHT SIDE": "technique_right.csv",
    "LEFT SIDE": "technique_left.csv",
    "REAR": "technique_rear.csv",
}

YOLO_MODEL = "yolo11n.pt"
POSE_MODEL = "pose_landmarker.task"


# ============================================================
# BODY SKELETON
# ============================================================

BODY_CONNECTIONS = [
    (11, 12),

    (11, 13),
    (13, 15),

    (12, 14),
    (14, 16),

    (11, 23),
    (12, 24),
    (23, 24),

    (23, 25),
    (25, 27),
    (27, 29),
    (29, 31),

    (24, 26),
    (26, 28),
    (28, 30),
    (30, 32),

    (27, 31),
    (28, 32),
]

BODY_INDICES = [
    11, 12,
    13, 14,
    15, 16,
    23, 24,
    25, 26,
    27, 28,
    29, 30,
    31, 32,
]


# ============================================================
# BASIC FUNCTIONS
# ============================================================

def clamp(value, minimum, maximum):
    return max(minimum, min(maximum, value))


def distance(point_a, point_b):

    if point_a is None or point_b is None:
        return 999999.0

    return math.hypot(
        point_a[0] - point_b[0],
        point_a[1] - point_b[1]
    )


def calculate_angle(point_a, point_b, point_c):

    if (
        point_a is None
        or point_b is None
        or point_c is None
    ):
        return None

    ba = (
        point_a[0] - point_b[0],
        point_a[1] - point_b[1]
    )

    bc = (
        point_c[0] - point_b[0],
        point_c[1] - point_b[1]
    )

    denominator = (
        math.hypot(*ba)
        * math.hypot(*bc)
    )

    if denominator <= 0:
        return None

    value = (
        (ba[0] * bc[0])
        + (ba[1] * bc[1])
    ) / denominator

    value = clamp(value, -1.0, 1.0)

    return math.degrees(
        math.acos(value)
    )


# ============================================================
# VIDEO INFO
# ============================================================

def get_video_info(video_path):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open video: {video_path}"
        )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    if fps <= 0:
        fps = 30.0

    frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    cap.release()

    return fps, frames, width, height


# ============================================================
# MEDIAPIPE
# ============================================================

def create_pose_landmarker():

    BaseOptions = (
        mp.tasks.BaseOptions
    )

    PoseLandmarker = (
        mp.tasks.vision.PoseLandmarker
    )

    PoseLandmarkerOptions = (
        mp.tasks.vision.PoseLandmarkerOptions
    )

    RunningMode = (
        mp.tasks.vision.RunningMode
    )

    options = PoseLandmarkerOptions(

        base_options=BaseOptions(
            model_asset_path=POSE_MODEL
        ),

        running_mode=RunningMode.VIDEO,

        num_poses=1,

        min_pose_detection_confidence=0.50,

        min_pose_presence_confidence=0.50,

        min_tracking_confidence=0.50,
    )

    return PoseLandmarker.create_from_options(
        options
    )


# ============================================================
# YOLO PERSON CANDIDATES
# ============================================================

def get_person_candidates(result):

    candidates = []

    if result.boxes is None:
        return candidates

    if result.boxes.xyxy is None:
        return candidates

    boxes = result.boxes

    xyxy = (
        boxes.xyxy
        .cpu()
        .numpy()
    )

    if boxes.conf is not None:

        confidences = (
            boxes.conf
            .cpu()
            .numpy()
        )

    else:

        confidences = [
            1.0
            for _ in xyxy
        ]

    if boxes.cls is not None:

        classes = (
            boxes.cls
            .cpu()
            .numpy()
        )

    else:

        classes = [
            0
            for _ in xyxy
        ]

    track_ids = None

    if boxes.id is not None:

        track_ids = (
            boxes.id
            .int()
            .cpu()
            .tolist()
        )

    for i, box in enumerate(xyxy):

        # COCO class 0 = person
        if int(classes[i]) != 0:
            continue

        x1, y1, x2, y2 = map(
            int,
            box
        )

        width = max(
            1,
            x2 - x1
        )

        height = max(
            1,
            y2 - y1
        )

        center_x = (
            x1 + x2
        ) / 2

        center_y = (
            y1 + y2
        ) / 2

        track_id = None

        if (
            track_ids is not None
            and i < len(track_ids)
        ):
            track_id = track_ids[i]

        candidates.append({

            "box": (
                x1,
                y1,
                x2,
                y2
            ),

            "center": (
                center_x,
                center_y
            ),

            "area": (
                width * height
            ),

            "confidence": float(
                confidences[i]
            ),

            "track_id": track_id,
        })

    return candidates


# ============================================================
# TARGET BOWLER SELECTION
# ============================================================

def select_target(
    candidates,
    previous_center,
    selected_track_id,
    frame_width,
    frame_height
):

    if not candidates:
        return None

    # --------------------------------------------------------
    # Keep same YOLO track
    # --------------------------------------------------------

    if selected_track_id is not None:

        same_id = [
            candidate
            for candidate in candidates
            if candidate["track_id"]
            == selected_track_id
        ]

        if same_id:

            if previous_center is None:
                return same_id[0]

            return min(
                same_id,
                key=lambda candidate:
                distance(
                    candidate["center"],
                    previous_center
                )
            )

    # --------------------------------------------------------
    # Recovery
    # --------------------------------------------------------

    frame_center = (
        frame_width / 2,
        frame_height / 2
    )

    def candidate_score(candidate):

        reference = (
            previous_center
            if previous_center is not None
            else frame_center
        )

        center_distance = distance(
            candidate["center"],
            reference
        )

        normalized_distance = (
            center_distance
            / max(
                1,
                math.hypot(
                    frame_width,
                    frame_height
                )
            )
        )

        area_score = min(
            1.0,
            candidate["area"]
            / (
                frame_width
                * frame_height
                * 0.50
            )
        )

        confidence_score = (
            candidate["confidence"]
        )

        return (
            area_score * 0.45
            + confidence_score * 0.35
            + (
                1
                - normalized_distance
            ) * 0.20
        )

    return max(
        candidates,
        key=candidate_score
    )


# ============================================================
# CONVERT MEDIAPIPE LANDMARKS
# ============================================================

def convert_landmarks(
    landmarks,
    crop_x,
    crop_y,
    crop_width,
    crop_height,
    frame_width,
    frame_height
):

    points = []

    for landmark in landmarks:

        x = (
            crop_x
            + landmark.x
            * crop_width
        )

        y = (
            crop_y
            + landmark.y
            * crop_height
        )

        x = clamp(
            x,
            0,
            frame_width - 1
        )

        y = clamp(
            y,
            0,
            frame_height - 1
        )

        points.append(
            (
                int(x),
                int(y)
            )
        )

    return points


# ============================================================
# BIOMECHANICAL METRICS
# ============================================================

def calculate_metrics(points):

    if points is None:
        return None

    if len(points) < 33:
        return None

    left_shoulder = points[11]
    right_shoulder = points[12]

    left_elbow = points[13]
    right_elbow = points[14]

    left_wrist = points[15]
    right_wrist = points[16]

    left_hip = points[23]
    right_hip = points[24]

    left_knee = points[25]
    right_knee = points[26]

    left_ankle = points[27]
    right_ankle = points[28]

    left_knee_angle = calculate_angle(
        left_hip,
        left_knee,
        left_ankle
    )

    right_knee_angle = calculate_angle(
        right_hip,
        right_knee,
        right_ankle
    )

    return {

        "left_knee_angle":
            left_knee_angle,

        "right_knee_angle":
            right_knee_angle,

        "left_shoulder":
            left_shoulder,

        "right_shoulder":
            right_shoulder,

        "left_elbow":
            left_elbow,

        "right_elbow":
            right_elbow,

        "left_wrist":
            left_wrist,

        "right_wrist":
            right_wrist,

        "left_hip":
            left_hip,

        "right_hip":
            right_hip,

        "left_knee":
            left_knee,

        "right_knee":
            right_knee,

        "left_ankle":
            left_ankle,

        "right_ankle":
            right_ankle,
    }


# ============================================================
# PHASE ESTIMATION
# ============================================================

def estimate_phase(
    frame_index,
    total_frames
):

    progress = (
        frame_index
        / max(
            1,
            total_frames
        )
    )

    if progress < 0.50:

        return "RUN-UP"

    elif progress < 0.67:

        return "DELIVERY STRIDE"

    elif progress < 0.78:

        return "BFC / FFC"

    elif progress < 0.87:

        return "RELEASE"

    else:

        return "FOLLOW-THROUGH"


# ============================================================
# TECHNIQUE ANALYSIS
# ============================================================

def analyze_front_leg(
    metrics,
    previous_metrics,
    phase
):

    if metrics is None:

        return (
            "Pose not available",
            "WAITING"
        )

    left_angle = (
        metrics["left_knee_angle"]
    )

    right_angle = (
        metrics["right_knee_angle"]
    )

    angles = [
        value
        for value in [
            left_angle,
            right_angle
        ]
        if value is not None
    ]

    if not angles:

        return (
            "Knee position could not be measured.",
            "WAITING"
        )

    current_angle = min(
        angles
    )

    # --------------------------------------------------------
    # Only evaluate bracing around delivery.
    # --------------------------------------------------------

    if phase in [
        "BFC / FFC",
        "RELEASE"
    ]:

        if previous_metrics is not None:

            previous_angles = [
                value
                for value in [
                    previous_metrics[
                        "left_knee_angle"
                    ],

                    previous_metrics[
                        "right_knee_angle"
                    ]
                ]

                if value is not None
            ]

            if previous_angles:

                previous_angle = min(
                    previous_angles
                )

                knee_change = (
                    previous_angle
                    - current_angle
                )

                # Smaller angle = more knee flexion.
                if knee_change > 12:

                    return (

                        "Front-leg position shows "
                        "noticeable collapse during "
                        "the delivery phase. "
                        "Maintain a controlled, "
                        "stable/braced position "
                        "through release.",

                        "ATTENTION"
                    )

        return (

            "Front-leg position appears "
            "controlled and stable through "
            "the delivery phase.",

            "GOOD"
        )

    if phase == "RUN-UP":

        return (

            "Build a consistent and controlled "
            "run-up rhythm.",

            "INFO"
        )

    if phase == "DELIVERY STRIDE":

        return (

            "Delivery stride is being analysed "
            "for front-leg control.",

            "INFO"
        )

    if phase == "FOLLOW-THROUGH":

        return (

            "Continue a controlled transition "
            "into the follow-through.",

            "INFO"
        )

    return (
        "Technique is being analysed.",
        "INFO"
    )


# ============================================================
# VIEW-SPECIFIC FEEDBACK
# ============================================================

def get_view_feedback(
    view_name,
    phase,
    metrics,
    previous_metrics
):

    front_text, status = analyze_front_leg(
        metrics,
        previous_metrics,
        phase
    )

    if view_name == "FRONT":

        return (
            front_text,
            status
        )

    if view_name == "RIGHT SIDE":

        if phase in [
            "BFC / FFC",
            "RELEASE"
        ]:

            return (

                "Right-side view: observe "
                "front-leg control, delivery "
                "stride and release movement.",

                status
            )

        return (

            "Right-side view is analysing "
            "sagittal delivery mechanics.",

            "INFO"
        )

    if view_name == "LEFT SIDE":

        if phase in [
            "BFC / FFC",
            "RELEASE"
        ]:

            return (

                "Left-side view: observe "
                "trunk, shoulder and "
                "bowling-arm coordination.",

                "INFO"
            )

        return (

            "Left-side view is analysing "
            "upper-body coordination.",

            "INFO"
        )

    if view_name == "REAR":

        if phase in [
            "BFC / FFC",
            "RELEASE"
        ]:

            return (

                "Rear view: observe hip and "
                "shoulder alignment together "
                "with landing symmetry.",

                "INFO"
            )

        return (

            "Rear view is analysing overall "
            "body alignment.",

            "INFO"
        )

    return (
        "Technique is being analysed.",
        "INFO"
    )


# ============================================================
# DRAW SKELETON
# ============================================================

def draw_skeleton(
    frame,
    points
):

    if points is None:
        return

    # Body lines
    for start, end in BODY_CONNECTIONS:

        if (
            start >= len(points)
            or end >= len(points)
        ):
            continue

        cv2.line(
            frame,
            points[start],
            points[end],
            (0, 255, 0),
            3,
            cv2.LINE_AA
        )

    # Body joints only
    for index in BODY_INDICES:

        if index >= len(points):
            continue

        cv2.circle(
            frame,
            points[index],
            5,
            (0, 255, 255),
            -1
        )


# ============================================================
# DRAW TARGET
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
        (255, 180, 0),
        2
    )

    cv2.putText(
        frame,
        "TARGET",
        (
            x1,
            max(
                25,
                y1 - 8
            )
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 180, 0),
        2,
        cv2.LINE_AA
    )


# ============================================================
# DRAW TECHNIQUE PANEL
# ============================================================

def draw_panel(
    frame,
    view_name,
    phase,
    status,
    observation,
    target_locked
):

    height, width = (
        frame.shape[:2]
    )

    panel_height = 145

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (0, 0),
        (
            width,
            panel_height
        ),
        (0, 0, 0),
        -1
    )

    frame[:] = cv2.addWeighted(
        overlay,
        0.68,
        frame,
        0.32,
        0
    )

    # Title

    cv2.putText(
        frame,
        f"CricketIQ AI | {view_name}",
        (18, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    # Phase

    cv2.putText(
        frame,
        f"Phase: {phase}",
        (18, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    # Status

    if status == "GOOD":

        status_color = (
            0,
            255,
            0
        )

    elif status == "ATTENTION":

        status_color = (
            0,
            200,
            255
        )

    elif status == "WAITING":

        status_color = (
            0,
            100,
            255
        )

    else:

        status_color = (
            255,
            255,
            255
        )

    cv2.putText(
        frame,
        f"Technique: {status}",
        (18, 86),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        status_color,
        2,
        cv2.LINE_AA
    )

    # Target

    target_text = (
        "TARGET LOCKED"
        if target_locked
        else "TARGET SEARCHING"
    )

    target_color = (
        (0, 255, 0)
        if target_locked
        else (0, 100, 255)
    )

    cv2.putText(
        frame,
        target_text,
        (
            width - 235,
            30
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        target_color,
        2,
        cv2.LINE_AA
    )

    # Observation

    text = observation

    if len(text) > 105:

        split_position = text.rfind(
            " ",
            0,
            105
        )

        if split_position < 30:
            split_position = 105

        line1 = text[
            :split_position
        ]

        line2 = text[
            split_position:
        ].strip()

        lines = [
            line1,
            line2
        ]

    else:

        lines = [
            text
        ]

    y = 115

    for line in lines[:2]:

        cv2.putText(
            frame,
            line,
            (18, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        y += 18


# ============================================================
# CSV
# ============================================================

def save_csv(
    csv_path,
    rows
):

    fieldnames = [
        "frame",
        "phase",
        "status",
        "observation",
        "left_knee_angle",
        "right_knee_angle",
        "target_locked",
    ]

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(rows)


# ============================================================
# PROCESS ONE CAMERA
# ============================================================

def process_view(
    view_name,
    input_path,
    output_path,
    csv_path,
    yolo_model
):

    print()
    print("=" * 70)
    print(
        f"PROCESSING: {view_name}"
    )
    print("=" * 70)

    if not os.path.exists(
        input_path
    ):

        print(
            f"Missing video: {input_path}"
        )

        return

    fps, total_frames, width, height = (
        get_video_info(
            input_path
        )
    )

    cap = cv2.VideoCapture(
        input_path
    )

    if not cap.isOpened():

        print(
            "Could not open video."
        )

        return

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(
            *"mp4v"
        ),
        fps,
        (
            width,
            height
        )
    )

    selected_track_id = None

    previous_center = None

    last_pose = None

    last_bbox = None

    previous_metrics = None

    rows = []

    frame_index = 0

    target_frames = 0

    pose_frames = 0

    # --------------------------------------------------------
    # Create MediaPipe only once per view
    # --------------------------------------------------------

    with create_pose_landmarker() as pose_landmarker:

        while True:

            success, frame = (
                cap.read()
            )

            if not success:
                break

            # =================================================
            # YOLO TRACKING
            # =================================================

            try:

                results = yolo_model.track(

                    frame,

                    persist=True,

                    classes=[0],

                    conf=0.25,

                    verbose=False
                )

                result = results[0]

                candidates = (
                    get_person_candidates(
                        result
                    )
                )

            except Exception as error:

                print(
                    f"\nYOLO error "
                    f"frame {frame_index}: "
                    f"{error}"
                )

                candidates = []

            target = select_target(

                candidates,

                previous_center,

                selected_track_id,

                width,

                height
            )

            target_locked = (
                target is not None
            )

            # =================================================
            # TARGET UPDATE
            # =================================================

            if target_locked:

                target_frames += 1

                bbox = target[
                    "box"
                ]

                previous_center = (
                    target["center"]
                )

                if target[
                    "track_id"
                ] is not None:

                    selected_track_id = (
                        target[
                            "track_id"
                        ]
                    )

            else:

                bbox = last_bbox

            # =================================================
            # MEDIAPIPE POSE
            # =================================================

            current_metrics = None

            if target_locked and bbox:

                x1, y1, x2, y2 = bbox

                pad_x = int(
                    (x2 - x1) * 0.12
                )

                pad_y = int(
                    (y2 - y1) * 0.12
                )

                crop_x1 = int(
                    clamp(
                        x1 - pad_x,
                        0,
                        width - 1
                    )
                )

                crop_y1 = int(
                    clamp(
                        y1 - pad_y,
                        0,
                        height - 1
                    )
                )

                crop_x2 = int(
                    clamp(
                        x2 + pad_x,
                        0,
                        width - 1
                    )
                )

                crop_y2 = int(
                    clamp(
                        y2 + pad_y,
                        0,
                        height - 1
                    )
                )

                crop = frame[
                    crop_y1:crop_y2,
                    crop_x1:crop_x2
                ]

                if crop.size > 0:

                    rgb = cv2.cvtColor(
                        crop,
                        cv2.COLOR_BGR2RGB
                    )

                    mp_image = mp.Image(

                        image_format=(
                            mp.ImageFormat.SRGB
                        ),

                        data=rgb
                    )

                    timestamp_ms = int(
                        (
                            frame_index
                            / fps
                        ) * 1000
                    )

                    try:

                        pose_result = (
                            pose_landmarker
                            .detect_for_video(
                                mp_image,
                                timestamp_ms
                            )
                        )

                        if (
                            pose_result.pose_landmarks
                        ):

                            landmarks = (
                                pose_result
                                .pose_landmarks[0]
                            )

                            points = (
                                convert_landmarks(

                                    landmarks,

                                    crop_x1,
                                    crop_y1,

                                    crop_x2
                                    - crop_x1,

                                    crop_y2
                                    - crop_y1,

                                    width,
                                    height
                                )
                            )

                            last_pose = points

                            last_bbox = bbox

                            current_metrics = (
                                calculate_metrics(
                                    points
                                )
                            )

                            if current_metrics:

                                pose_frames += 1

                    except Exception as error:

                        print(
                            f"\nMediaPipe error "
                            f"frame {frame_index}: "
                            f"{error}"
                        )

            # =================================================
            # HOLD LAST VALID POSE
            # =================================================

            points_to_draw = (
                last_pose
            )

            if (
                current_metrics is None
                and points_to_draw is not None
            ):

                current_metrics = (
                    calculate_metrics(
                        points_to_draw
                    )
                )

            # =================================================
            # PHASE
            # =================================================

            phase = estimate_phase(
                frame_index,
                total_frames
            )

            # =================================================
            # TECHNIQUE FEEDBACK
            # =================================================

            observation, status = (
                get_view_feedback(

                    view_name,

                    phase,

                    current_metrics,

                    previous_metrics
                )
            )

            if current_metrics is not None:

                previous_metrics = (
                    current_metrics
                )

            # =================================================
            # DRAW
            # =================================================

            if points_to_draw is not None:

                draw_skeleton(
                    frame,
                    points_to_draw
                )

            if bbox is not None:

                draw_target_box(
                    frame,
                    bbox
                )

            draw_panel(

                frame,

                view_name,

                phase,

                status,

                observation,

                target_locked
            )

            # =================================================
            # CSV ROW
            # =================================================

            left_angle = ""

            right_angle = ""

            if current_metrics:

                if (
                    current_metrics[
                        "left_knee_angle"
                    ] is not None
                ):

                    left_angle = round(
                        current_metrics[
                            "left_knee_angle"
                        ],
                        2
                    )

                if (
                    current_metrics[
                        "right_knee_angle"
                    ] is not None
                ):

                    right_angle = round(
                        current_metrics[
                            "right_knee_angle"
                        ],
                        2
                    )

            rows.append({

                "frame":
                    frame_index,

                "phase":
                    phase,

                "status":
                    status,

                "observation":
                    observation,

                "left_knee_angle":
                    left_angle,

                "right_knee_angle":
                    right_angle,

                "target_locked":
                    int(
                        target_locked
                    ),
            })

            # =================================================
            # WRITE
            # =================================================

            writer.write(
                frame
            )

            frame_index += 1

            if frame_index % 30 == 0:

                print(
                    f"\rFrames: "
                    f"{frame_index}/"
                    f"{total_frames}",
                    end=""
                )

    cap.release()

    writer.release()

    save_csv(
        csv_path,
        rows
    )

    print()
    print()
    print(
        f"COMPLETED: {view_name}"
    )

    print(
        f"Total frames  : {frame_index}"
    )

    print(
        f"Target frames : {target_frames}"
    )

    print(
        f"Pose frames   : {pose_frames}"
    )

    print(
        f"Video saved   : {output_path}"
    )

    print(
        f"CSV saved     : {csv_path}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 70)
    print(
        "CricketIQ AI"
    )
    print(
        "360° BOWLING TECHNIQUE ANALYZER"
    )
    print("=" * 70)

    # --------------------------------------------------------
    # Check models
    # --------------------------------------------------------

    if not os.path.exists(
        YOLO_MODEL
    ):

        print(
            f"ERROR: {YOLO_MODEL} not found."
        )

        return

    if not os.path.exists(
        POSE_MODEL
    ):

        print(
            f"ERROR: {POSE_MODEL} not found."
        )

        return

    # --------------------------------------------------------
    # Load YOLO
    # --------------------------------------------------------

    print(
        "\nLoading YOLO..."
    )

    try:

        yolo_model = YOLO(
            YOLO_MODEL
        )

    except Exception as error:

        print(
            "YOLO loading failed:"
        )

        print(error)

        return

    print(
        "YOLO loaded successfully."
    )

    # --------------------------------------------------------
    # Process all four views
    # --------------------------------------------------------

    for view_name in VIDEO_FILES:

        try:

            process_view(

                view_name,

                VIDEO_FILES[
                    view_name
                ],

                OUTPUT_FILES[
                    view_name
                ],

                CSV_FILES[
                    view_name
                ],

                yolo_model
            )

        except Exception as error:

            print()
            print(
                f"{view_name} FAILED:"
            )

            print(error)

    # --------------------------------------------------------
    # Finished
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "360° TECHNIQUE ANALYSIS COMPLETED"
    )
    print("=" * 70)

    print(
        "\nGenerated videos:"
    )

    for output in (
        OUTPUT_FILES.values()
    ):

        if os.path.exists(
            output
        ):

            print(
                f"  [OK] {output}"
            )

        else:

            print(
                f"  [MISSING] {output}"
            )

    print(
        "\nGenerated CSV files:"
    )

    for output in (
        CSV_FILES.values()
    ):

        if os.path.exists(
            output
        ):

            print(
                f"  [OK] {output}"
            )

        else:

            print(
                f"  [MISSING] {output}"
            )

    print("=" * 70)


if __name__ == "__main__":
    main()