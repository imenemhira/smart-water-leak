import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(page_title="Water Leak Detection", page_icon="💧", layout="wide")

LINK_COLORS = {1: "#0EA5E9", 2: "#8B5CF6", 3: "#F59E0B", 4: "#10B981"}
ALERT = "#E0453F"

# ---------- Styling ----------
st.markdown(
    f"""
<style>
.stApp {{
    background:
        radial-gradient(900px 520px at 6% -5%, rgba(139,92,246,.22), transparent 62%),
        radial-gradient(800px 520px at 100% 8%, rgba(14,165,233,.26), transparent 62%),
        radial-gradient(700px 500px at 50% 105%, rgba(236,72,153,.15), transparent 65%);
}}
.hero {{
    font-size: clamp(2.2rem, 5vw, 3.8rem); font-weight: 800; line-height: 1.02;
    letter-spacing: -0.03em; margin: 0 0 8px;
    background: linear-gradient(95deg, #0EA5E9, #8B5CF6 55%, #EC4899);
    -webkit-background-clip: text; background-clip: text; color: transparent;
}}
.lede {{ font-size: 1.1rem; opacity: .75; margin-bottom: 1.5rem; max-width: 52ch; }}
.stButton > button {{
    width: 100%; border: 0; border-radius: 12px; padding: .8rem 1rem;
    font-weight: 700; font-size: 1.05rem; color: #fff;
    background: linear-gradient(90deg, #0EA5E9, #8B5CF6, #EC4899);
}}
.stButton > button:hover {{ color: #fff; filter: brightness(1.08); }}
.st-key-demand input {{ border-left: 6px solid #EC4899 !important; }}
.st-key-pressure input {{ border-left: 6px solid #6366F1 !important; }}
.st-key-link1 input {{ border-left: 6px solid {LINK_COLORS[1]} !important; }}
.st-key-link2 input {{ border-left: 6px solid {LINK_COLORS[2]} !important; }}
.st-key-link3 input {{ border-left: 6px solid {LINK_COLORS[3]} !important; }}
.st-key-link4 input {{ border-left: 6px solid {LINK_COLORS[4]} !important; }}
.result {{ margin-top: 14px; padding: 16px 20px; border-radius: 14px; border: 2px solid; }}
.result b {{ display: block; font-size: 1.35rem; }}
.result.leak {{ border-color: {ALERT}; background: rgba(224,69,63,.12); color: {ALERT}; }}
.result.ok {{ border-color: #1E8E6A; background: rgba(30,142,106,.12); color: #1E8E6A; }}
</style>
""",
    unsafe_allow_html=True,
)


# ---------- Helpers ----------
def mix(base: str, alert: str, t: float) -> str:
    """Blend two hex colors; t=0 gives base, t=1 gives alert."""
    b = [int(base[i:i + 2], 16) for i in (1, 3, 5)]
    a = [int(alert[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(b, a))


def network_svg(values: dict, leak_link: int | None) -> str:
    """Draw the four pipes. Color shifts toward red and width grows with drift."""
    geo = {
        1: ("M50 165 H170", (86, 150), (86, 190), (110, 165)),
        2: ("M170 165 L300 70", (212, 96), (212, 114), (235, 117)),
        3: ("M170 165 L300 270", (212, 244), (212, 262), (235, 217)),
        4: ("M300 270 H430", (344, 300), (400, 300), (365, 270)),
    }
    parts = []
    for n, (path, tag, val, _) in geo.items():
        v = values[n]
        m = min(abs(v) / 10, 1)
        color = mix(LINK_COLORS[n], ALERT, m * 0.8)
        parts.append(
            f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{10 + m * 8}" stroke-linecap="round"/>'
        )
        parts.append(f'<text x="{tag[0]}" y="{tag[1]}" font-size="13" font-weight="600" fill="{LINK_COLORS[n]}">Link {n}</text>')
        parts.append(f'<text x="{val[0]}" y="{val[1]}" font-size="12" fill="#8FAAB8">{v:+g}%</text>')
    nodes = "".join(
        f'<circle cx="{x}" cy="{y}" r="10" fill="#F7FAFB" stroke="#8B5CF6" stroke-width="3"/>'
        for x, y in [(170, 165), (300, 70), (300, 270), (430, 270)]
    )
    reservoir = (
        '<rect x="22" y="145" width="40" height="40" rx="8" fill="#F7FAFB" stroke="#8B5CF6" stroke-width="3"/>'
        '<text x="14" y="212" font-size="13" font-weight="600" fill="#8FAAB8">Reservoir</text>'
    )
    drop = ""
    if leak_link:
        x, y = geo[leak_link][3]
        drop = (
            f'<path transform="translate({x},{y + 14})" fill="{ALERT}" '
            'd="M0 -8 C-5 0 -7 4 -7 7 a7 7 0 0 0 14 0 c0 -3 -2 -7 -7 -15z"/>'
        )
    return f'<svg viewBox="0 0 480 330" width="100%">{"".join(parts)}{nodes}{reservoir}{drop}</svg>'


# ---------- Header ----------
st.markdown('<div class="hero">Find the leak before the pipe tells you.</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="lede">Enter how far today’s readings drift from normal. '
    "The model flags a possible leak and shows which pipe is moving the most.</div>",
    unsafe_allow_html=True,
)

left, right = st.columns([1, 1.1], gap="large")

# ---------- Inputs ----------
with left:
    st.subheader("💧 Sensor readings")
    st.caption("Percent difference from each sensor’s baseline. Negative values mean a drop.")

    demand = st.number_input("Average demand difference (%)", value=0.0, step=0.1, key="demand")
    pressure = st.number_input("Average pressure difference (%)", value=0.0, step=0.1, key="pressure")

    c1, c2 = st.columns(2)
    link1 = c1.number_input("Link 1 difference (%)", value=0.0, step=0.1, key="link1")
    link2 = c2.number_input("Link 2 difference (%)", value=0.0, step=0.1, key="link2")
    link3 = c1.number_input("Link 3 difference (%)", value=0.0, step=0.1, key="link3")
    link4 = c2.number_input("Link 4 difference (%)", value=0.0, step=0.1, key="link4")

    submitted = st.button("Check for leaks")

values = {1: link1, 2: link2, 3: link3, 4: link4}
worst = max(values, key=lambda k: abs(values[k]))

# ---------- Prediction ----------
leak_link = None
result_html = ""

if submitted:
    data = {
        "AvgDemand_PercentDiff": demand,
        "AvgPressure_PercentDiff": pressure,
        "Link1_PercentDiff": link1,
        "Link2_PercentDiff": link2,
        "Link3_PercentDiff": link3,
        "Link4_PercentDiff": link4,
    }
    try:
        response = requests.post(API_URL, json=data, timeout=10)
        response.raise_for_status()
        result = response.json()

        if result["prediction"] == 1:
            leak_link = worst
            result_html = (
                f'<div class="result leak"><b>🚨 Water leak detected</b>'
                f"Largest drift is on Link {worst}. Inspect that section first.</div>"
            )
        else:
            result_html = (
                '<div class="result ok"><b>✅ No water leak detected</b>'
                "Readings are within the range the model treats as normal.</div>"
            )
    except requests.exceptions.RequestException:
        st.error("Could not connect to the API. Make sure FastAPI is running.")

# ---------- Network view ----------
with right:
    st.subheader("Network view")
    st.caption("Pipes warm up as their readings drift from normal.")
    st.markdown(network_svg(values, leak_link), unsafe_allow_html=True)
    if result_html:
        st.markdown(result_html, unsafe_allow_html=True)
