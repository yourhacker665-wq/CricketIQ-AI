"""CricketIQ AI - Streamlit dashboard for per-player 4-view bowling analysis."""
from __future__ import annotations

import base64
import html
import shutil
import subprocess
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

try:
    import adaptive_video_processor_technique as processor
    PROCESSOR_IMPORT_ERROR = None
except Exception as import_error:
    processor = None
    PROCESSOR_IMPORT_ERROR = str(import_error)

st.set_page_config(page_title="CricketIQ AI - Technique", page_icon="🏏", layout="wide")
BASE_DIR = Path(__file__).resolve().parent
RUNS_DIR = BASE_DIR / "criiq_runs"

VIEWS = {
    "Front View": ("technique_front.csv", "technique_front.mp4", "Knee angles, head offset, shoulder tilt and hip tilt"),
    "Right Side View": ("technique_right.csv", "technique_right.mp4", "2D trunk lean, elbow angles and shoulder angles"),
    "Left Side View": ("technique_left.csv", "technique_left.mp4", "2D trunk lean, elbow angles and shoulder angles"),
    "Rear View": ("technique_rear.csv", "technique_rear.mp4", "Shoulder tilt, hip tilt and shoulder/hip tilt difference"),
}

MEASUREMENTS = [
    "left_knee_angle", "right_knee_angle", "left_elbow_angle", "right_elbow_angle",
    "left_shoulder_angle", "right_shoulder_angle", "left_ankle_angle", "right_ankle_angle",
    "trunk_lean", "shoulder_tilt", "hip_tilt",
    "shoulder_hip_tilt_difference", "head_offset"
]


def load_csv(path):
    try:
        return pd.read_csv(path) if Path(path).is_file() else None
    except Exception:
        return None


def numeric_values(df, column):
    if df is None or column not in df.columns:
        return pd.Series(dtype="float64")
    return pd.to_numeric(df[column], errors="coerce").dropna()


def pose_coverage(df):
    if df is None or df.empty or "pose_detected" not in df.columns:
        return 0.0
    return float(
        pd.to_numeric(df["pose_detected"], errors="coerce")
        .fillna(0).mean() * 100.0
    )


def status(df):
    coverage = pose_coverage(df)
    if df is None or df.empty or coverage < 35:
        return "WAITING"
    if coverage < 70:
        return "ATTENTION"
    return "INFO"


def attention_count(df):
    if df is None or "pose_detected" not in df.columns:
        return 0
    detected = pd.to_numeric(
        df["pose_detected"], errors="coerce"
    ).fillna(0)
    return int((detected == 0).sum())


def observation(df):
    if df is None or df.empty:
        return "No report available. Upload the four camera views and run the analysis."

    coverage = pose_coverage(df)
    detected = int(
        pd.to_numeric(
            df.get("pose_detected", 0), errors="coerce"
        ).fillna(0).sum()
    )

    if coverage < 35:
        return (
            f"Insufficient pose data: landmarks were detected in only "
            f"{coverage:.1f}% of frames. Check player visibility, lighting "
            "and camera framing."
        )

    values = []
    for key, label in (
        ("left_knee_angle", "Left knee"),
        ("right_knee_angle", "Right knee"),
        ("left_elbow_angle", "Left elbow"),
        ("right_elbow_angle", "Right elbow"),
        ("trunk_lean", "Trunk lean"),
    ):
        nums = numeric_values(df, key)
        if len(nums) >= 3:
            values.append(f"{label}: median {nums.median():.1f}°")

    text = (
        f"Pose landmarks detected in {coverage:.1f}% of frames "
        f"({detected}/{len(df)})."
    )

    if values:
        text += " 2D measurements — " + "; ".join(values[:3]) + "."

    text += (
        " Values are camera-plane estimates, not 3D biomechanics "
        "or medical findings."
    )
    return text


def metric_summary(df, column):
    values = numeric_values(df, column)
    if values.empty:
        return None

    return {
        "Frames": int(values.count()),
        "Median": round(float(values.median()), 1),
        "10th percentile": round(float(values.quantile(0.10)), 1),
        "90th percentile": round(float(values.quantile(0.90)), 1),
    }


METRIC_GUIDE = {
    "left_knee_angle": (
        "Left knee angle",
        "2D bend at the left knee",
        "Review the side/front annotated video to confirm which leg is the front leg during delivery."
    ),
    "right_knee_angle": (
        "Right knee angle",
        "2D bend at the right knee",
        "Review the side/front annotated video to confirm which leg is the front leg during delivery."
    ),
    "left_elbow_angle": (
        "Left elbow angle",
        "2D angle at the left elbow",
        "Check the bowling-arm sequence in the side view; this value alone cannot assess legality or technique quality."
    ),
    "right_elbow_angle": (
        "Right elbow angle",
        "2D angle at the right elbow",
        "Check the bowling-arm sequence in the side view; this value alone cannot assess legality or technique quality."
    ),
    "left_shoulder_angle": (
        "Left shoulder angle",
        "2D shoulder-to-arm angle",
        "Compare frames through the action; camera perspective changes the projected angle."
    ),
    "right_shoulder_angle": (
        "Right shoulder angle",
        "2D shoulder-to-arm angle",
        "Compare frames through the action; camera perspective changes the projected angle."
    ),
    "left_ankle_angle": (
        "Left ankle angle",
        "2D angle around the left ankle",
        "Use the side view to inspect foot placement and ankle visibility; this is not a ground-force measurement."
    ),
    "right_ankle_angle": (
        "Right ankle angle",
        "2D angle around the right ankle",
        "Use the side view to inspect foot placement and ankle visibility; this is not a ground-force measurement."
    ),
    "trunk_lean": (
        "Trunk lean",
        "Upper-body lean in the camera image plane",
        "Review balance and trunk position around delivery; a single camera cannot measure true 3D lean."
    ),
    "shoulder_tilt": (
        "Shoulder line tilt",
        "Tilt of the shoulder line in the image",
        "Compare with the rear/front view and keep the camera level."
    ),
    "hip_tilt": (
        "Hip line tilt",
        "Tilt of the hip line in the image",
        "Compare with the rear/front view; this is not hip rotation."
    ),
    "shoulder_hip_tilt_difference": (
        "Shoulder–hip tilt difference",
        "Difference between projected shoulder and hip line tilts",
        "This is not true hip–shoulder separation or rotational separation."
    ),
    "head_offset": (
        "Head offset",
        "Head position relative to the hip midpoint, scaled by torso length",
        "Review head stability across consecutive frames; this is a 2D positional estimate."
    ),
}


def measurement_table_for_view(df):
    rows = []

    if df is None or df.empty:
        return rows

    for key in MEASUREMENTS:
        summary = metric_summary(df, key)
        if not summary:
            continue

        label, meaning, advice = METRIC_GUIDE.get(
            key,
            (key.replace("_", " ").title(), "", "")
        )

        spread = (
            summary["90th percentile"] -
            summary["10th percentile"]
        )

        unit = "%" if key == "head_offset" else "°"

        rows.append({
            "Measurement": label,
            "Median": f"{summary['Median']:.1f}{unit}",
            "10–90% span": f"{spread:.1f}{unit}",
            "Valid frames": summary["Frames"],
            "What it represents": meaning,
            "Review point": advice,
        })

    return rows


def render_bowling_action_report(data):
    st.subheader("🏏 Bowling Action Report")

    st.caption(
        "Measured body-position patterns from the four camera views. "
        "The report describes what the video measurements show; it does "
        "not label a movement as correct/incorrect without validated, "
        "phase-specific reference data."
    )

    valid_views = [
        (view, df)
        for view, df in data.items()
        if (
            df is not None
            and not df.empty
            and pose_coverage(df) >= 35
        )
    ]

    if not valid_views:
        st.warning(
            "Not enough usable pose data to create a bowling-action report. "
            "Check player visibility and camera framing, then analyse again."
        )
        return

    all_rows = []

    for view, df in valid_views:
        for row in measurement_table_for_view(df):
            all_rows.append({
                "Camera view": view,
                **row
            })

    if all_rows:
        st.markdown("### 1. Body-position measurements")
        st.dataframe(
            pd.DataFrame(all_rows),
            use_container_width=True,
            hide_index=True
        )

    st.markdown("### 2. What the measurements suggest")

    notes = []

    for view, df in valid_views:
        if pose_coverage(df) < 50:
            notes.append(
                f"**{view}:** usable landmarks are intermittent, "
                "so treat its measurements as provisional."
            )

        for key in (
            "trunk_lean",
            "head_offset",
            "shoulder_hip_tilt_difference"
        ):
            vals = numeric_values(df, key)

            if len(vals) >= 5:
                spread = float(
                    vals.quantile(.90) - vals.quantile(.10)
                )

                unit = "%" if key == "head_offset" else "°"
                label = METRIC_GUIDE[key][0]

                notes.append(
                    f"**{view} — {label}:** median "
                    f"{vals.median():.1f}{unit}; middle 80% of measured "
                    f"frames spans {spread:.1f}{unit}. This describes "
                    "variation in the clip, not a pass/fail score."
                )

    if notes:
        for note in notes:
            st.write("• " + note)
    else:
        st.info(
            "Not enough repeated measurements for a stable pattern summary. "
            "Use the per-view measurement table below."
        )

    st.markdown("### 3. Strengths and consistency observations")

    consistency_found = False

    for view, df in valid_views:
        for key in (
            "trunk_lean",
            "head_offset",
            "left_knee_angle",
            "right_knee_angle"
        ):
            vals = numeric_values(df, key)

            if len(vals) >= 8:
                spread = float(
                    vals.quantile(.90) - vals.quantile(.10)
                )

                label = METRIC_GUIDE.get(key, (key,))[0]
                unit = "%" if key == "head_offset" else "°"

                st.write(
                    f"• **{view} — {label}:** the measured values span "
                    f"{spread:.1f}{unit} across the middle 80% of usable "
                    "frames. This is a repeatability observation only; "
                    "it does not establish that the movement is "
                    "biomechanically ideal."
                )

                consistency_found = True

    if not consistency_found:
        st.write(
            "No repeatability observation can be made yet because "
            "there are too few valid measurements."
        )

    st.markdown("### 4. Improvement review points")

    st.write(
        "• Review knee and ankle measurements alongside the actual "
        "foot-contact frames; this version does not detect Back Foot "
        "Contact (BFC) or Front Foot Contact (FFC) reliably."
    )

    st.write(
        "• Review elbow and shoulder measurements across the full "
        "side-view sequence; one median value cannot describe the "
        "bowling-arm action."
    )

    st.write(
        "• Compare head offset and trunk lean across consecutive "
        "frames to inspect balance, not just one frame."
    )

    st.write(
        "• Record all four cameras at the same time, keep the full "
        "body visible, and avoid camera movement for a fairer comparison."
    )

    st.markdown("### 5. Phase and biomechanics limitations")

    st.warning(
        "BFC, FFC, ball release, joint loading, ground-reaction force, "
        "true 3D hip/shoulder rotation and injury risk are not confirmed "
        "by this version. Phase labels are wrist-motion estimates only. "
        "The displayed angles are 2D camera-plane projections and must "
        "not be compared with universal ideal-angle ranges."
    )


def ensure_browser_video(path):
    """Create H.264 browser copy if an FFmpeg executable is available."""
    path = Path(path)
    browser_path = path.with_name(path.stem + "_browser.mp4")

    if (
        browser_path.is_file()
        and browser_path.stat().st_mtime >= path.stat().st_mtime
        and browser_path.stat().st_size > 1000
    ):
        return browser_path

    ffmpeg = shutil.which("ffmpeg")

    if not ffmpeg:
        try:
            import imageio_ffmpeg
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg = None

    if ffmpeg:
        command = [
            ffmpeg, "-y", "-i", str(path), "-an",
            "-vcodec", "libx264",
            "-pix_fmt", "yuv420p",
            "-preset", "veryfast",
            "-movflags", "+faststart",
            str(browser_path)
        ]

        try:
            subprocess.run(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
                timeout=900
            )

            if (
                browser_path.is_file()
                and browser_path.stat().st_size > 1000
            ):
                return browser_path

        except Exception:
            pass

    return path


def show_four_videos(run_dir):
    st.subheader("🎥 360° Bowling Video Analysis")

    if not shutil.which("ffmpeg"):
        try:
            import imageio_ffmpeg  # noqa: F401
        except Exception:
            st.warning(
                "FFmpeg was not detected in PATH or imageio-ffmpeg. "
                "Install `ffmpeg` or `imageio-ffmpeg` if a browser player shows 0:00 or fails to play."
            )

    cards = ""

    for i, (name, info) in enumerate(VIEWS.items()):
        path = Path(run_dir) / info[1]

        if path.is_file() and path.stat().st_size > 0:
            browser_path = ensure_browser_video(path)

            try:
                encoded = base64.b64encode(
                    browser_path.read_bytes()
                ).decode("ascii")

                video_html = (
                    f'<video id="video{i}" controls muted '
                    f'playsinline preload="metadata">'
                    f'<source src="data:video/mp4;base64,{encoded}" '
                    f'type="video/mp4">'
                    "MP4 playback unsupported by this browser."
                    "</video>"
                )

            except Exception:
                video_html = (
                    '<div class="missing">Unable to load video</div>'
                )

        else:
            video_html = (
                '<div class="missing">'
                'Video not available for this view'
                '</div>'
            )

        cards += (
            f'<div class="video-card">'
            f'<h3>{html.escape(name)}</h3>'
            f'{video_html}'
            f'<div class="individual-controls">'
            f'<button onclick="playOne({i})">▶ Play</button>'
            f'<button class="stop" onclick="stopOne({i})">■ Stop</button>'
            f'</div>'
            f'<p>{html.escape(info[2])}</p>'
            f'</div>'
        )

    page = f'''<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
body {{
    margin:0;
    background:#0e1117;
    color:white;
    font-family:Arial,sans-serif;
}}
.global-controls {{
    display:flex;
    gap:12px;
    margin-bottom:20px;
    flex-wrap:wrap;
}}
button {{
    background:#168b55;
    color:white;
    border:0;
    border-radius:7px;
    padding:11px 19px;
    cursor:pointer;
    font-weight:bold;
}}
button.stop {{
    background:#c0392b;
}}
.grid {{
    display:grid;
    grid-template-columns:1fr 1fr;
    gap:20px;
}}
.video-card {{
    background:#1c2029;
    border-radius:12px;
    padding:14px;
    min-width:0;
}}
h3 {{
    margin:0 0 12px;
    font-size:19px;
}}
video {{
    width:100%;
    aspect-ratio:16/9;
    background:black;
    border-radius:8px;
    object-fit:contain;
}}
.individual-controls {{
    display:flex;
    gap:10px;
    margin-top:10px;
}}
p {{
    color:#b8c0cc;
    font-size:13px;
    margin-bottom:2px;
}}
.missing {{
    height:180px;
    display:flex;
    align-items:center;
    justify-content:center;
    background:black;
    color:#ff7777;
}}
@media(max-width:650px) {{
    .grid {{
        grid-template-columns:1fr;
    }}
}}
</style>
</head>
<body>
<div class="global-controls">
<button onclick="playAll()">▶ PLAY ALL 4 VIDEOS</button>
<button class="stop" onclick="stopAll()">■ STOP ALL</button>
</div>
<div class="grid">{cards}</div>
<script>
function playOne(i) {{
    const v=document.getElementById("video"+i);
    if(v){{v.play().catch(()=>{{}});}}
}}
function stopOne(i) {{
    const v=document.getElementById("video"+i);
    if(v){{v.pause();v.currentTime=0;}}
}}
function playAll() {{
    for(let i=0;i<4;i++)playOne(i);
}}
function stopAll() {{
    for(let i=0;i<4;i++)stopOne(i);
}}
</script>
</body>
</html>'''

    components.html(page, height=850, scrolling=True)


def save_upload(upload, destination):
    suffix = Path(upload.name).suffix.lower()

    if suffix not in {".mp4", ".mov", ".avi", ".mkv"}:
        suffix = ".mp4"

    destination = Path(destination).with_suffix(suffix)

    with open(destination, "wb") as output:
        output.write(upload.getbuffer())

    return destination


if "analysis_run_dir" not in st.session_state:
    st.session_state.analysis_run_dir = ""

if "player_name" not in st.session_state:
    st.session_state.player_name = ""

if "player_type" not in st.session_state:
    st.session_state.player_type = "Bowler"


st.title("🏏 CricketIQ AI")
st.caption(
    "AI-Powered Cricket Bowling Technique & Biomechanics Analyzer"
)

section = st.sidebar.radio(
    "Select Section",
    [
        "360° Technique Overview",
        "Front-Leg Technique",
        "Phase Analysis",
        "Camera Analysis",
        "Annotated Videos"
    ]
)

run_dir = (
    Path(st.session_state.analysis_run_dir)
    if st.session_state.analysis_run_dir
    else None
)


if section == "360° Technique Overview":

    st.header("🌐 360° Bowling Technique Overview")

    with st.expander(
        "📤 Upload a player's four camera views",
        expanded=(run_dir is None or not run_dir.is_dir())
    ):
        st.write(
            "Upload four videos of the same bowling action: Front, "
            "Right Side, Left Side and Rear. Each analysis gets a "
            "separate run folder; previous players' reports are not reused."
        )

        with st.form(
            "cricketiq_upload_form",
            clear_on_submit=False
        ):
            player_name_input = st.text_input(
                "Player Name",
                value=st.session_state.player_name,
                placeholder="Enter player name"
            )

            player_type_input = st.selectbox(
                "Player Type",
                ["Bowler", "All-Rounder"],
                index=(
                    0 if st.session_state.player_type == "Bowler"
                    else 1
                )
            )

            up1 = st.file_uploader(
                "Front View Video",
                type=["mp4", "mov", "avi", "mkv"],
                key="upload_front"
            )

            up2 = st.file_uploader(
                "Right Side View Video",
                type=["mp4", "mov", "avi", "mkv"],
                key="upload_right"
            )

            up3 = st.file_uploader(
                "Left Side View Video",
                type=["mp4", "mov", "avi", "mkv"],
                key="upload_left"
            )

            up4 = st.file_uploader(
                "Rear View Video",
                type=["mp4", "mov", "avi", "mkv"],
                key="upload_rear"
            )

            submitted = st.form_submit_button(
                "🚀 ANALYZE FOUR VIDEOS",
                use_container_width=True
            )

        if submitted:

            uploads = {
                "Front View": up1,
                "Right Side View": up2,
                "Left Side View": up3,
                "Rear View": up4
            }

            missing = [
                name
                for name, uploaded in uploads.items()
                if uploaded is None
            ]

            if missing:
                st.error(
                    "Upload all four views before analysis: "
                    + ", ".join(missing)
                )

            elif PROCESSOR_IMPORT_ERROR:
                st.error(
                    "Processor could not be loaded: "
                    + PROCESSOR_IMPORT_ERROR
                )

            else:
                st.session_state.analysis_run_dir = ""
                st.session_state.player_name = (
                    player_name_input.strip() or "Player"
                )
                st.session_state.player_type = player_type_input

                run_id = uuid.uuid4().hex
                current_run = RUNS_DIR / run_id
                input_dir = current_run / "uploaded_videos"

                input_dir.mkdir(
                    parents=True,
                    exist_ok=True
                )

                saved_paths = {}
                upload_names = [
                    "front", "right", "left", "rear"
                ]

                for (view_name, uploaded), short_name in zip(
                    uploads.items(),
                    upload_names
                ):
                    saved_paths[view_name] = str(
                        save_upload(
                            uploaded,
                            input_dir / short_name
                        )
                    )

                progress_bar = st.progress(0.0)
                progress_text = st.empty()

                try:

                    def report_progress(fraction, message):
                        progress_bar.progress(
                            max(
                                0.0,
                                min(1.0, float(fraction))
                            )
                        )
                        progress_text.text(message)

                    result_summary = processor.process_uploaded_views(
                        saved_paths,
                        str(current_run),
                        str(BASE_DIR),
                        report_progress
                    )

                    st.session_state.analysis_run_dir = str(
                        current_run
                    )

                    st.session_state.analysis_results = result_summary

                    progress_bar.progress(1.0)

                    progress_text.success(
                        "Four-view analysis completed. "
                        "Review the videos and measured values below."
                    )

                    st.rerun()

                except Exception as error:
                    progress_text.error(
                        f"Analysis failed: {error}"
                    )

                    st.error(
                        "No new report was published. Check that "
                        "yolo11n.pt and pose_landmarker.task are beside "
                        "the Python files, then retry."
                    )

    run_dir = (
        Path(st.session_state.analysis_run_dir)
        if st.session_state.analysis_run_dir
        else None
    )

    if run_dir is None or not run_dir.is_dir():
        st.info(
            "Upload the four camera videos above to create a fresh analysis report."
        )
        st.stop()

    data = {
        view: load_csv(run_dir / info[0])
        for view, info in VIEWS.items()
    }

    total_frames = sum(
        len(df)
        for df in data.values()
        if df is not None
    )

    pose_frames = sum(
        int(
            pd.to_numeric(
                df.get("pose_detected", 0),
                errors="coerce"
            ).fillna(0).sum()
        )
        for df in data.values()
        if df is not None
    )

    available_views = sum(
        df is not None
        for df in data.values()
    )

    mean_coverage = (
        sum(
            pose_coverage(df)
            for df in data.values()
            if df is not None
        ) / max(1, available_views)
    )

    if st.session_state.player_name:
        st.caption(
            f"Player: **{st.session_state.player_name}**  ·  "
            f"Type: **{st.session_state.player_type}**"
        )

    # Main player report appears before technical diagnostics.
    render_bowling_action_report(data)

    st.divider()

    show_four_videos(run_dir)

    with st.expander(
        "Technical diagnostics — frame count and camera coverage",
        expanded=False
    ):
        a, b, c, d = st.columns(4)

        a.metric("Camera Views", "4")
        b.metric("Frames Analysed", total_frames)
        c.metric("Pose-Detected Frames", pose_frames)
        d.metric(
            "Average Pose Coverage",
            f"{mean_coverage:.1f}%"
        )

        columns = st.columns(4)

        for col, (view, info) in zip(
            columns,
            VIEWS.items()
        ):
            df = data[view]
            current = status(df)

            with col:
                st.markdown(f"### {view}")

                if current == "ATTENTION":
                    st.warning("LOW COVERAGE — REVIEW VIDEO")

                elif current == "INFO":
                    st.info("POSE DATA AVAILABLE")

                else:
                    st.error("INSUFFICIENT POSE DATA")

                st.write(
                    f"Frames: {len(df) if df is not None else 0}"
                )

                st.write(
                    f"Pose coverage: {pose_coverage(df):.1f}%"
                )

                st.markdown("**Measured focus**")
                st.write(info[2])

                st.markdown("**Latest observation**")
                st.caption(observation(df))


elif section == "Front-Leg Technique":

    st.header("🦵 Front-Leg Technique Analysis")

    if run_dir is None or not run_dir.is_dir():
        st.info(
            "Upload the four camera videos in 360° Technique Overview first."
        )
        st.stop()

    df = load_csv(
        run_dir / VIEWS["Front View"][0]
    )

    if df is None:
        st.error(
            "Front-view report is missing. Run the analysis again."
        )
        st.stop()

    coverage = pose_coverage(df)

    if coverage < 35:
        st.warning(
            f"Only {coverage:.1f}% of frames have usable pose "
            "measurements. The front-leg report is incomplete."
        )
    else:
        st.info(
            f"Front-view pose coverage: {coverage:.1f}%"
        )

    st.markdown("### Latest observation")
    st.write(observation(df))

    st.markdown(
        "### Knee-angle measurements (2D image-plane)"
    )

    for key, label in (
        ("left_knee_angle", "Left knee"),
        ("right_knee_angle", "Right knee")
    ):
        summary = metric_summary(df, key)

        if summary:
            x, y, z = st.columns(3)

            x.metric(
                f"{label} median",
                f"{summary['Median']:.1f}°"
            )

            y.metric(
                f"{label} 10th percentile",
                f"{summary['10th percentile']:.1f}°"
            )

            z.metric(
                f"{label} 90th percentile",
                f"{summary['90th percentile']:.1f}°"
            )

    knee_cols = [
        c for c in [
            "left_knee_angle",
            "right_knee_angle"
        ]
        if c in df.columns
    ]

    if knee_cols:
        st.line_chart(
            df[knee_cols].apply(
                pd.to_numeric,
                errors="coerce"
            )
        )

    st.caption(
        "These are 2D projected angles. Camera perspective, player "
        "orientation and landmark visibility affect the values; "
        "compare only videos recorded from a similar camera position."
    )


elif section == "Phase Analysis":

    st.header("⏱️ Bowling Phase Analysis")

    if run_dir is None or not run_dir.is_dir():
        st.info(
            "Upload the four camera videos in 360° Technique Overview first."
        )
        st.stop()

    st.warning(
        "The app estimates broad phases from the detected wrist-motion "
        "pattern. 'Peak arm-speed proxy' is not a confirmed ball-release "
        "event; ball and foot-contact detection are not implemented."
    )

    tabs = st.tabs(list(VIEWS))

    for tab, (view, info) in zip(
        tabs,
        VIEWS.items()
    ):
        with tab:
            df = load_csv(
                run_dir / info[0]
            )

            if df is None:
                st.warning(
                    f"{info[0]} not found."
                )
                continue

            if "phase" in df.columns:
                st.write("Estimated movement segments")

                st.bar_chart(
                    df["phase"].fillna("Unknown").value_counts()
                )

            phase_cols = [
                c for c in [
                    "frame",
                    "time_seconds",
                    "phase",
                    "phase_confidence",
                    "selected_arm",
                    "arm_wrist_speed",
                    "pose_detected"
                ]
                if c in df.columns
            ]

            st.dataframe(
                df[phase_cols].tail(40),
                use_container_width=True,
                hide_index=True
            )


elif section == "Camera Analysis":

    st.header("📷 Detailed Camera Analysis")

    if run_dir is None or not run_dir.is_dir():
        st.info(
            "Upload the four camera videos in 360° Technique Overview first."
        )
        st.stop()

    for view, info in VIEWS.items():

        df = load_csv(
            run_dir / info[0]
        )

        st.subheader(view)

        if df is None:
            st.error(
                f"{info[0]} missing"
            )
            continue

        x, y, z = st.columns(3)

        x.metric(
            "Frames",
            len(df)
        )

        y.metric(
            "Pose coverage",
            f"{pose_coverage(df):.1f}%"
        )

        z.metric(
            "Frames without pose",
            attention_count(df)
        )

        st.markdown("**Measured focus**")
        st.write(info[2])

        st.markdown("**Observation**")
        st.write(observation(df))

        available = []

        for column in MEASUREMENTS:
            summary = metric_summary(df, column)

            if summary:
                available.append({
                    "Measurement": column.replace(
                        "_", " "
                    ).title(),
                    **summary
                })

        if available:
            st.markdown(
                "**Measured values across this video**"
            )

            st.dataframe(
                pd.DataFrame(available),
                use_container_width=True,
                hide_index=True
            )

        else:
            st.warning(
                "No reliable numeric measurements were produced for this view."
            )

        st.divider()


else:

    st.header("🎥 Annotated Technique Videos")

    if run_dir is None or not run_dir.is_dir():
        st.info(
            "Upload the four camera videos in 360° Technique Overview first."
        )
        st.stop()

    show_four_videos(run_dir)


st.divider()

st.caption(
    "CricketIQ AI — 2D video-based technique observations. Results depend "
    "on camera angle, player visibility, video quality and pose-estimation performance."
)