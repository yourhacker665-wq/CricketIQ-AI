import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# CRICKETIQ AI — 360° RESEARCH BIOMECHANICS DASHBOARD
# ============================================================

st.set_page_config(
    page_title="CricketIQ AI — 360° Biomechanics",
    page_icon="🏏",
    layout="wide"
)

# -----------------------------
# CSS
# -----------------------------
st.markdown("""
<style>
.main-title {
    font-size: 34px;
    font-weight: 800;
}

.subtitle {
    color: #8b949e;
    font-size: 16px;
}

.metric-card {
    padding: 20px;
    border-radius: 14px;
    border: 1px solid rgba(128,128,128,0.25);
    margin-bottom: 15px;
}

.green {
    border-left: 6px solid #22c55e;
}

.yellow {
    border-left: 6px solid #f59e0b;
}

.red {
    border-left: 6px solid #ef4444;
}

.blue {
    border-left: 6px solid #3b82f6;
}

.small {
    color: #8b949e;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# RESEARCH DATABASE
# ============================================================

RESEARCH = {

    "knee_flexion_ffc": {
        "name": "Front Knee Flexion at FFC",
        "unit": "°",
        "direction": "low_is_concerning",

        # Research review reports reduced knee flexion <30°
        "threshold": 30.0,

        "reference": "< 30°",
        "reference_text":
            "Reduced knee flexion below 30° at front-foot contact "
            "has been reported as an injury-associated biomechanical pattern.",

        "source":
            "Biomechanical Evolution in Longitudinal Analysis of Lumbar Stress Injuries in Fast Bowlers (2025)",

        "pubmed":
            "PMID 41552182"
    },

    "shoulder_counter_rotation": {
        "name": "Shoulder Counter-Rotation",
        "unit": "°",
        "direction": "high_is_concerning",

        "threshold": 25.0,

        "reference": "> 25°",
        "reference_text":
            "Shoulder counter-rotation above 25° has been reported "
            "as a higher-loading / injury-associated pattern.",

        "source":
            "Biomechanical Evolution in Longitudinal Analysis of Lumbar Stress Injuries in Fast Bowlers (2025)",

        "pubmed":
            "PMID 41552182"
    },

    "trunk_lateral_flexion": {
        "name": "Trunk Lateral Flexion",
        "unit": "°",
        "direction": "research_associated",

        # No universal safe cutoff.
        "threshold": None,

        "reference": "Research-associated factor",
        "reference_text":
            "Greater trunk lateral flexion has been associated "
            "with lumbar loading/injury-related bowling mechanics.",

        "source":
            "Lumbar Spine Injury in Indian Fast Bowlers (2023)",

        "pubmed":
            "PMID 37766957"
    },

    "hip_shoulder_separation": {
        "name": "Hip–Shoulder Separation",
        "unit": "°",
        "direction": "research_associated",

        "threshold": None,

        "reference": "Research-associated factor",
        "reference_text":
            "Hip–shoulder separation is associated with bowling technique "
            "and trunk biomechanics, but no universal safe cutoff is established.",

        "source":
            "Cricket fast-bowling biomechanics literature",

        "pubmed":
            "Multiple studies"
    },

    "front_knee_release": {
        "name": "Front Knee Angle at Release",
        "unit": "°",
        "direction": "research_associated",

        "threshold": None,

        "reference": "Research-associated factor",
        "reference_text":
            "Front-knee mechanics at release are related to bowling "
            "technique and performance, but one universal injury-safe cutoff "
            "is not established.",

        "source":
            "Technique factors related to ball release speed and trunk injuries",

        "pubmed":
            "PMID 15552585"
    },

    "hip_flexion_ffc": {
        "name": "Hip Flexion at FFC",
        "unit": "°",
        "direction": "research_associated",

        "threshold": None,

        "reference": "Research-associated factor",
        "reference_text":
            "A prospective adolescent study found lower hip flexion at FFC "
            "in bowlers who later experienced low-back injury.",

        "source":
            "Lumbar load in adolescent fast bowlers",

        "pubmed":
            "PMID 25794969"
    },

    "thorax_lateral_flexion_release": {
        "name": "Thorax Lateral Flexion at Release",
        "unit": "°",
        "direction": "research_associated",

        "threshold": None,

        "reference": "Research-associated factor",
        "reference_text":
            "Greater thorax lateral flexion at release was observed "
            "in the injured group in a prospective adolescent study.",

        "source":
            "Lumbar load in adolescent fast bowlers",

        "pubmed":
            "PMID 25794969"
    }
}


# ============================================================
# FILE HELPERS
# ============================================================

def find_csv(filename):
    path = Path(filename)

    if path.exists():
        return path

    return None


def load_csv(filename):
    path = find_csv(filename)

    if path is None:
        return pd.DataFrame()

    try:
        df = pd.read_csv(path)

        # Remove accidental unnamed columns
        df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

        return df

    except Exception:
        return pd.DataFrame()


# ============================================================
# COLUMN FINDER
# ============================================================

def find_column(df, possible_names):

    if df.empty:
        return None

    normalized = {
        str(col).lower().replace(" ", "_").replace("-", "_"):
            col
        for col in df.columns
    }

    for name in possible_names:

        key = name.lower().replace(" ", "_").replace("-", "_")

        if key in normalized:
            return normalized[key]

    # Partial matching
    for normalized_name, original in normalized.items():

        for name in possible_names:

            key = name.lower().replace(" ", "_").replace("-", "_")

            if key in normalized_name:
                return original

    return None


# ============================================================
# SAFE NUMERIC VALUE
# ============================================================

def get_numeric(df, possible_names):

    col = find_column(df, possible_names)

    if col is None:
        return None

    values = pd.to_numeric(df[col], errors="coerce").dropna()

    if len(values) == 0:
        return None

    return float(values.median())


# ============================================================
# RESEARCH FLAG LOGIC
# ============================================================

def evaluate_metric(metric_key, value):

    metric = RESEARCH[metric_key]

    if value is None:
        return {
            "status": "No data",
            "class": "blue",
            "message": "Required measurement was not found in the CSV."
        }

    threshold = metric["threshold"]
    direction = metric["direction"]

    if threshold is None:

        return {
            "status": "Research-associated",
            "class": "yellow",
            "message":
                "Research reports an association, but there is no "
                "validated universal cutoff for this metric."
        }

    # LOW VALUE IS CONCERNING
    if direction == "low_is_concerning":

        if value < threshold:
            return {
                "status": "Higher biomechanical-risk flag",
                "class": "red",
                "message":
                    f"{value:.1f}° is below the research reference "
                    f"of {threshold:.0f}°."
            }

        elif value <= threshold + 5:
            return {
                "status": "Near reference threshold",
                "class": "yellow",
                "message":
                    f"{value:.1f}° is close to the research reference "
                    f"of {threshold:.0f}°."
            }

        else:
            return {
                "status": "Below-risk-threshold flag",
                "class": "green",
                "message":
                    f"{value:.1f}° is above the research reference "
                    f"of {threshold:.0f}°."
            }

    # HIGH VALUE IS CONCERNING
    if direction == "high_is_concerning":

        if value > threshold:
            return {
                "status": "Higher biomechanical-risk flag",
                "class": "red",
                "message":
                    f"{value:.1f}° is above the research reference "
                    f"of {threshold:.0f}°."
            }

        elif value >= threshold - 5:
            return {
                "status": "Near reference threshold",
                "class": "yellow",
                "message":
                    f"{value:.1f}° is close to the research reference "
                    f"of {threshold:.0f}°."
            }

        else:
            return {
                "status": "Below-risk-threshold flag",
                "class": "green",
                "message":
                    f"{value:.1f}° is below the research reference "
                    f"of {threshold:.0f}°."
            }

    return {
        "status": "Research-associated",
        "class": "yellow",
        "message": metric["reference_text"]
    }


# ============================================================
# METRIC CARD
# ============================================================

def show_metric_card(
    metric_key,
    value,
    camera,
    extra_note=""
):

    metric = RESEARCH[metric_key]
    result = evaluate_metric(metric_key, value)

    if value is None:
        value_text = "N/A"
    else:
        value_text = f"{value:.1f}{metric['unit']}"

    st.markdown(
        f"""
        <div class="metric-card {result['class']}">

        <h3>{metric['name']}</h3>

        <h2>{value_text}</h2>

        <p>
        <b>Research reference:</b>
        {metric['reference']}
        </p>

        <p>
        <b>Status:</b>
        {result['status']}
        </p>

        <p>
        {result['message']}
        </p>

        <p>
        <b>Camera:</b> {camera}
        </p>

        <p>
        <b>Why it matters:</b>
        {metric['reference_text']}
        </p>

        <p class="small">
        Source: {metric['source']} — {metric['pubmed']}
        </p>

        {f'<p class="small">{extra_note}</p>' if extra_note else ''}

        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# LOAD ALL CAMERA DATA
# ============================================================

front = load_csv("biomech_front.csv")
right = load_csv("biomech_right.csv")
left = load_csv("biomech_left.csv")
rear = load_csv("biomech_rear.csv")


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🏏 CricketIQ AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "360° Overview",
        "Research Flags",
        "Phase Analysis",
        "Camera Analysis",
        "Research Library"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Research-based biomechanics analysis.\n\n"
    "Risk flags indicate research-associated movement patterns "
    "and are not a medical diagnosis."
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🏏 CricketIQ AI — 360° Bowling Analysis</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-Powered Cricket Performance & Biomechanics Analyzer</div>',
    unsafe_allow_html=True
)

st.divider()


# ============================================================
# OVERVIEW
# ============================================================

if page == "360° Overview":

    st.header("📊 360° Analysis Overview")

    data = {
        "Front": front,
        "Right": right,
        "Left": left,
        "Rear": rear
    }

    cols = st.columns(4)

    for i, (name, df) in enumerate(data.items()):

        with cols[i]:

            if df.empty:
                frames = 0
            else:
                frames = len(df)

            st.metric(
                f"{name} View",
                f"{frames} frames"
            )

    st.divider()

    st.subheader("🎥 Camera Coverage")

    camera_info = [
        (
            "Front View",
            "Knee mechanics, balance, alignment, head position"
        ),
        (
            "Right Side",
            "Run-up, BFC, FFC, release and follow-through"
        ),
        (
            "Left Side",
            "Hip rotation, trunk and non-bowling arm"
        ),
        (
            "Rear View",
            "Shoulder/hip alignment and landing symmetry"
        )
    ]

    for title, description in camera_info:

        st.markdown(
            f"### 📷 {title}\n"
            f"{description}"
        )


# ============================================================
# RESEARCH FLAGS
# ============================================================

elif page == "Research Flags":

    st.header("🚦 Research-Based Biomechanical Flags")

    st.write(
        "The values below are calculated from the available biomechanics CSV files "
        "and compared with published research references where a numerical "
        "reference is available."
    )

    st.divider()

    # -------------------------
    # FRONT KNEE FLEXION
    # -------------------------

    knee_flexion = get_numeric(
        front,
        [
            "front_knee_flexion",
            "knee_flexion",
            "front_knee_flexion_ffc"
        ]
    )

    if knee_flexion is None:

        # Try converting extension-style knee angle to flexion
        knee_extension = get_numeric(
            front,
            [
                "left_knee_angle",
                "right_knee_angle",
                "front_knee_angle"
            ]
        )

        if knee_extension is not None:
            knee_flexion = 180.0 - knee_extension

    st.subheader("🦵 Front Knee Flexion at FFC")

    show_metric_card(
        "knee_flexion_ffc",
        knee_flexion,
        "Front View"
    )

    # -------------------------
    # SHOULDER COUNTER ROTATION
    # -------------------------

    scr = get_numeric(
        rear,
        [
            "shoulder_counter_rotation",
            "shoulder_counterrotation",
            "scr"
        ]
    )

    st.subheader("🔄 Shoulder Counter-Rotation")

    show_metric_card(
        "shoulder_counter_rotation",
        scr,
        "Rear View"
    )

    # -------------------------
    # TRUNK LATERAL FLEXION
    # -------------------------

    trunk_ltf = get_numeric(
        left,
        [
            "trunk_lateral_flexion",
            "lateral_trunk_flexion",
            "ltf"
        ]
    )

    st.subheader("🧍 Trunk Lateral Flexion")

    show_metric_card(
        "trunk_lateral_flexion",
        trunk_ltf,
        "Left / Side View"
    )

    # -------------------------
    # HIP SHOULDER SEPARATION
    # -------------------------

    hss = get_numeric(
        rear,
        [
            "shoulder_hip_separation",
            "hip_shoulder_separation",
            "hss"
        ]
    )

    st.subheader("🔄 Hip–Shoulder Separation")

    show_metric_card(
        "hip_shoulder_separation",
        hss,
        "Rear View"
    )

    # -------------------------
    # FRONT KNEE RELEASE
    # -------------------------

    knee_release = get_numeric(
        right,
        [
            "front_knee_release",
            "knee_angle_release",
            "front_knee_angle_release"
        ]
    )

    st.subheader("🦵 Front Knee at Release")

    show_metric_card(
        "front_knee_release",
        knee_release,
        "Right Side"
    )

    # -------------------------
    # HIP FLEXION
    # -------------------------

    hip_flexion = get_numeric(
        right,
        [
            "front_hip_flexion",
            "hip_flexion_ffc",
            "front_hip_angle"
        ]
    )

    st.subheader("🦵 Hip Flexion at FFC")

    show_metric_card(
        "hip_flexion_ffc",
        hip_flexion,
        "Right Side"
    )

    # -------------------------
    # THORAX LATERAL FLEXION
    # -------------------------

    thorax_ltf = get_numeric(
        left,
        [
            "thorax_lateral_flexion",
            "thoracic_lateral_flexion",
            "trunk_lateral_flexion_release"
        ]
    )

    st.subheader("🧍 Thorax Lateral Flexion at Release")

    show_metric_card(
        "thorax_lateral_flexion_release",
        thorax_ltf,
        "Left Side"
    )

    st.divider()

    st.warning(
        "⚠️ A red flag means the measured movement matches a research-associated "
        "pattern. It does NOT mean the player has an injury."
    )


# ============================================================
# PHASE ANALYSIS
# ============================================================

elif page == "Phase Analysis":

    st.header("⏱️ Bowling Phase Analysis")

    st.write(
        "The delivery is divided into five major phases."
    )

    phases = [
        (
            "1️⃣ RUN-UP",
            "Approach speed and movement preparation."
        ),
        (
            "2️⃣ BFC",
            "Back-foot contact and delivery-stride preparation."
        ),
        (
            "3️⃣ FFC",
            "Front-foot contact, front-leg mechanics and braking."
        ),
        (
            "4️⃣ RELEASE",
            "Ball-release body position and trunk/arm mechanics."
        ),
        (
            "5️⃣ FOLLOW-THROUGH",
            "Post-release balance and landing movement."
        )
    ]

    for title, description in phases:

        st.markdown(
            f"""
            ### {title}

            {description}

            ---
            """
        )


# ============================================================
# CAMERA ANALYSIS
# ============================================================

elif page == "Camera Analysis":

    st.header("📷 Individual Camera Analysis")

    camera_data = [
        ("Front", front),
        ("Right", right),
        ("Left", left),
        ("Rear", rear)
    ]

    for name, df in camera_data:

        st.subheader(f"📷 {name} Camera")

        if df.empty:

            st.warning(
                f"No biomechanics CSV found for {name} camera."
            )

        else:

            st.success(
                f"{len(df)} analysed frames available."
            )

            st.dataframe(
                df.head(20),
                use_container_width=True
            )


# ============================================================
# RESEARCH LIBRARY
# ============================================================

elif page == "Research Library":

    st.header("📚 Research Library")

    sources = [

        (
            "Biomechanical Evolution in Longitudinal Analysis "
            "of Lumbar Stress Injuries in Fast Bowlers",
            "2025",
            "PMID 41552182"
        ),

        (
            "Lumbar Spine Injury in Indian Fast Bowlers: "
            "3D Biomechanical Analysis and Prevention Strategies",
            "2023",
            "PMID 37766957"
        ),

        (
            "Cricket Fast Bowling Technique and Lumbar Bone Stress Injury",
            "2020",
            "PMID 32910096"
        ),

        (
            "Lumbar load in adolescent fast bowlers: "
            "A prospective injury study",
            "2015",
            "PMID 25794969"
        ),

        (
            "Technique factors related to ball release speed "
            "and trunk injuries in high performance cricket fast bowlers",
            "2004",
            "PMID 15552585"
        ),

        (
            "The relationship between bowling action classification "
            "and three-dimensional lower trunk motion",
            "2007",
            "PMID 17926175"
        )
    ]

    for title, year, pmid in sources:

        st.markdown(
            f"""
            ### 📄 {title}

            **Year:** {year}  
            **PubMed:** {pmid}

            ---
            """
        )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "CricketIQ AI • BSc IT Project • Research-based biomechanics analysis"
)