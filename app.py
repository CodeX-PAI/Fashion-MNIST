import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from data_and_model import FashionCNN

# ---------------------------------------------------------
# 1. PAGE CONFIG & CUSTOM THEME
# ---------------------------------------------------------
st.set_page_config(
    page_title="Fashion-MNIST CNN + MLflow",
    page_icon="👕",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    /* Soft warm background */
    .stApp {
        background: #FBF7F2;
        color: #3b2314;
    }
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 2px solid #E6D6EC;
    }
    section[data-testid="stSidebar"] * {
        color: #3b2314 !important;
    }
    /* Hero banner with requested warm palette */
    .hero {
        background: linear-gradient(120deg, #A0522D 0%, #B22222 55%, #FF8C00 100%);
        padding: 28px 32px;
        border-radius: 18px;
        margin-bottom: 20px;
        box-shadow: 0 8px 24px rgba(160, 82, 45, 0.28);
    }
    .hero h1 {
        margin: 0;
        font-size: 2.1rem;
        color: #FBF7F2;
        font-weight: 800;
    }
    .hero p {
        margin: 6px 0 0;
        color: #F6C5C5;
        font-size: 1.05rem;
        font-weight: 500;
    }
    /* Metric cards */
    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E6D6EC;
        border-left: 6px solid #A0522D;
        padding: 16px;
        border-radius: 14px;
        box-shadow: 0 4px 12px rgba(139, 69, 19, 0.08);
    }
    div[data-testid="stMetric"] label {
        color: #8B4513 !important;
        font-weight: 700;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #B22222 !important;
        font-size: 1.8rem;
        font-weight: 800;
    }
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        background: #E6D6EC;
        border-radius: 10px;
        padding: 10px 20px;
        color: #8B4513;
        font-weight: 700;
        border: none;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #A0522D, #FF8C00) !important;
        color: #FFFFFF !important;
    }
    /* Info cards */
    .card {
        background: #FFFFFF;
        border: 1px solid #C3D7E8;
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 16px;
        box-shadow: 0 4px 12px rgba(195, 215, 232, 0.35);
    }
    .card h4 {
        color: #A0522D;
        margin-top: 0;
    }
    /* Prediction box */
    <div class="pred-box" style="background-color: #D4EDDA; border-color: #28A745;">
    .pred-box {
        background: #F6C5C5;
        border: 2px solid #B22222;
        border-radius: 14px;
        padding: 18px 24px;
        margin-bottom: 12px;
    }
    .pred-box .label {
        color: #8B4513;
        font-weight: 800;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .pred-box .value {
        color: #3b2314;
        font-size: 2rem;
        font-weight: 800;
    }
    .badge {
        display: inline-block;
        background: #C3D7E8;
        color: #3b2314;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
    }
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# 2. CONSTANTS & TEAM RUN DATA (FROM YOUR SCREENSHOTS)
# ---------------------------------------------------------
CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

# Real per-epoch values from your MLflow screenshots
TEAM_RUNS = {
    "valuable-koi-974": {
        "final_accuracy": 91.14,
        "epochs": [1, 2, 3, 4, 5],
        "test_accuracy": [86.0, 88.5, 89.8, 90.8, 91.14],
        "train_loss": [0.47, 0.31, 0.26, 0.23, 0.205],
    },
    "painted-sow-979": {
        "final_accuracy": 90.79,
        "epochs": [1, 2, 3, 4, 5],
        "test_accuracy": [87.1, 89.1, 89.2, 89.7, 90.79],
        "train_loss": [0.46, 0.30, 0.26, 0.23, 0.205],
    },
    "dazzling-roo-203": {
        "final_accuracy": 90.70,
        "epochs": [1, 2, 3, 4, 5],
        "test_accuracy": [86.6, 89.2, 89.7, 89.3, 90.70],
        "train_loss": [0.47, 0.31, 0.26, 0.23, 0.21],
    },
    "awesome-perch-222": {
        "final_accuracy": 90.29,
        "epochs": [1, 2, 3, 4, 5],
        "test_accuracy": [86.9, 89.0, 89.5, 90.2, 90.29],
        "train_loss": [0.46, 0.30, 0.26, 0.23, 0.205],
    },
    "fearless-mole-714": {
        "final_accuracy": 90.21,
        "epochs": [1, 2, 3, 4, 5],
        "test_accuracy": [88.1, 87.8, 90.1, 90.3, 90.21],
        "train_loss": [0.46, 0.30, 0.255, 0.225, 0.205],
    },
}

# Color palette requested
PALETTE = {
    "pink": "#F6C5C5",
    "blue": "#C3D7E8",
    "lilac": "#E6D6EC",
    "cream": "#FBF7F2",
    "sienna": "#A0522D",
    "orange": "#FF8C00",
    "silver": "#C0C0C0",
    "saddle": "#8B4513",
    "firebrick": "#B22222",
}


# ---------------------------------------------------------
# 3. LOAD MODEL
# ---------------------------------------------------------
@st.cache_resource
def load_model():
    model = FashionCNN()
    model.load_state_dict(
        torch.load("fashion_model.pth", map_location=torch.device("cpu"))
    )
    model.eval()
    return model


try:
    model = load_model()
    model_loaded = True
except Exception:
    model_loaded = False
    model = None

# ---------------------------------------------------------
# 4. HERO BANNER
# ---------------------------------------------------------
st.markdown(
    """
<div class="hero">
    <h1>👕 Fashion-MNIST Classifier</h1>
    <p>PyTorch CNN + MLflow Experiment Tracking Dashboard</p>
</div>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# 5. SIDEBAR
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### 👥 Team CodeX")
    st.markdown("""
    - **Maira Khan**
    - **Sheema Awais**
    - **Inshra Imran**
    """)
    st.divider()


# ---------------------------------------------------------
# 6. HELPER: MLFLOW-STYLE CHARTS WITH WARM PALETTE
# ---------------------------------------------------------
def mlflow_style_charts(run_name: str):
    data = TEAM_RUNS[run_name]
    epochs = data["epochs"]

    # 1) final_accuracy single bar (like MLflow left chart)
    fig_acc = go.Figure(
        go.Bar(
            x=[run_name],
            y=[data["final_accuracy"]],
            marker_color=PALETTE["sienna"],
            text=[f"{data['final_accuracy']}"],
            textposition="inside",
            textfont=dict(color="#FFFFFF", size=15, family="Arial Black"),
        )
    )
    fig_acc.update_layout(
        title=dict(text="final_accuracy", font=dict(color="#3b2314", size=15)),
        plot_bgcolor="#FBF7F2",
        paper_bgcolor="#FBF7F2",
        height=290,
        margin=dict(l=30, r=20, t=50, b=40),
        yaxis=dict(range=[80, 95], gridcolor="#E6D6EC", zeroline=False),
        xaxis=dict(showgrid=False),
        showlegend=True,
        legend=dict(orientation="h", y=-0.2, font=dict(size=11, color="#8B4513")),
    )
    fig_acc.add_annotation(
        x=0.98,
        y=-0.25,
        xref="paper",
        yref="paper",
        text=f"— {run_name}",
        showarrow=False,
        font=dict(color=PALETTE["sienna"], size=11),
    )

    # 2) test_accuracy line over epochs
    fig_test = go.Figure(
        go.Scatter(
            x=epochs,
            y=data["test_accuracy"],
            mode="lines+markers",
            line=dict(color=PALETTE["orange"], width=3),
            marker=dict(
                size=8,
                color=PALETTE["firebrick"],
                line=dict(width=1.5, color="#FFFFFF"),
            ),
            name=f"{run_name} (test_accuracy)",
        )
    )
    fig_test.update_layout(
        title=dict(text="test_accuracy", font=dict(color="#3b2314", size=15)),
        xaxis_title="Step",
        yaxis_title="Accuracy (%)",
        plot_bgcolor="#FBF7F2",
        paper_bgcolor="#FBF7F2",
        height=290,
        margin=dict(l=30, r=20, t=50, b=50),
        yaxis=dict(gridcolor="#E6D6EC", zeroline=False),
        xaxis=dict(dtick=1, gridcolor="#F6C5C5", zeroline=False),
        showlegend=True,
        legend=dict(orientation="h", y=-0.25, font=dict(size=11, color="#8B4513")),
    )

    # 3) train_loss line over epochs
    fig_loss = go.Figure(
        go.Scatter(
            x=epochs,
            y=data["train_loss"],
            mode="lines+markers",
            line=dict(color=PALETTE["saddle"], width=3),
            marker=dict(
                size=8, color=PALETTE["sienna"], line=dict(width=1.5, color="#FFFFFF")
            ),
            name=f"{run_name} (train_loss)",
        )
    )
    fig_loss.update_layout(
        title=dict(text="train_loss", font=dict(color="#3b2314", size=15)),
        xaxis_title="Step",
        yaxis_title="Loss",
        plot_bgcolor="#FBF7F2",
        paper_bgcolor="#FBF7F2",
        height=290,
        margin=dict(l=30, r=20, t=50, b=50),
        yaxis=dict(gridcolor="#E6D6EC", zeroline=False),
        xaxis=dict(dtick=1, gridcolor="#F6C5C5", zeroline=False),
        showlegend=True,
        legend=dict(orientation="h", y=-0.25, font=dict(size=11, color="#8B4513")),
    )

    return fig_acc, fig_test, fig_loss


# ---------------------------------------------------------
# 7. TABS
# ---------------------------------------------------------
tab1, tab2 = st.tabs(
    [
        "🔍 Live Classifier",
        "📈 MLflow Run Metrics (Curves)",
    ]
)

# ---------------------------------------------------------
# TAB 1: LIVE CLASSIFIER
# ---------------------------------------------------------
with tab1:
    st.markdown("### 🔍 Upload a Clothing Image")
    st.write(
        "Accepted formats: **JPG, JPEG, PNG, WEBP**. Image is resized to 28x28 grayscale for the model."
    )

    uploaded_file = st.file_uploader(
        "Choose an image...", type=["jpg", "jpeg", "png", "webp"]
    )

    if uploaded_file is not None:
        original_img = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns([1, 2])

        with col1:
            st.markdown("#### Uploaded Image")
            st.image(original_img, use_container_width=True)

        with col2:
            if not model_loaded:
                st.error("❌ `fashion_model.pth` not found in this folder.")
            else:
                gray_img = original_img.convert("L")
                transform = transforms.Compose(
                    [
                        transforms.Resize((28, 28)),
                        transforms.ToTensor(),
                        transforms.Normalize((0.5,), (0.5,)),
                    ]
                )
                tensor_img = transform(gray_img).unsqueeze(0)

                with torch.no_grad():
                    outputs = model(tensor_img)
                    probs = F.softmax(outputs, dim=1)[0].numpy()
                    pred_idx = int(np.argmax(probs))
                    second_idx = int(np.argsort(probs)[-2])

                st.markdown(
                    f"""
                <div class="pred-box">
                    <div class="label">Top Prediction</div>
                    <div class="value">{CLASS_NAMES[pred_idx]}</div>
                </div>
                """,
                    unsafe_allow_html=True,
                )

                c1, c2 = st.columns(2)
                c1.metric("Confidence", f"{probs[pred_idx]*100:.2f}%")
                c2.metric(
                    "2nd Guess",
                    f"{CLASS_NAMES[second_idx]} ({probs[second_idx]*100:.1f}%)",
                )

                # Sorted bar chart for all 10 classes
                df = pd.DataFrame(
                    {"Class": CLASS_NAMES, "Confidence (%)": (probs * 100).round(2)}
                ).sort_values("Confidence (%)", ascending=False)

                fig_prob = go.Figure(
                    go.Bar(
                        x=df["Class"],
                        y=df["Confidence (%)"],
                        marker_color=[
                            (
                                PALETTE["firebrick"]
                                if c == CLASS_NAMES[pred_idx]
                                else PALETTE["blue"]
                            )
                            for c in df["Class"]
                        ],
                        text=[f"{v:.1f}%" for v in df["Confidence (%)"]],
                        textposition="outside",
                    )
                )
                fig_prob.update_layout(
                    title="Confidence Across All 10 Classes",
                    plot_bgcolor="#FBF7F2",
                    paper_bgcolor="#FBF7F2",
                    yaxis=dict(
                        range=[0, 100], gridcolor="#E6D6EC", title="Probability (%)"
                    ),
                    xaxis=dict(title="Clothing Class"),
                    height=360,
                    margin=dict(l=20, r=20, t=50, b=80),
                )
                st.plotly_chart(fig_prob, use_container_width=True)

                st.caption(
                    f"The highlighted bar is the top prediction **{CLASS_NAMES[pred_idx]} ({probs[pred_idx]*100:.1f}%)**. "
                    f"Other classes like **{CLASS_NAMES[second_idx]}** appear only as secondary probabilities."
                )

# ---------------------------------------------------------
# TAB 2: MLFLOW RUN METRICS (CURVES LIKE MLFLOW UI)
# ---------------------------------------------------------
with tab2:
    st.markdown("### 📈 MLflow Experiment Comparison — Training Curves")
    st.write(
        "Select any run to view its `final_accuracy` bar, `test_accuracy` and `train_loss` curves across 5 epochs — styled like the MLflow UI."
    )

    selected_run = st.selectbox(
        "Choose an MLflow Run:",
        options=list(TEAM_RUNS.keys()),
        format_func=lambda r: f"{r}  —  {TEAM_RUNS[r]['final_accuracy']}%",
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Final Accuracy", f"{TEAM_RUNS[selected_run]['final_accuracy']}%")
    c2.metric(
        "Best Test Accuracy", f"{max(TEAM_RUNS[selected_run]['test_accuracy']):.2f}%"
    )
    c3.metric("Min Train Loss", f"{min(TEAM_RUNS[selected_run]['train_loss']):.3f}")

    fig_acc, fig_test, fig_loss = mlflow_style_charts(selected_run)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.plotly_chart(fig_acc, use_container_width=True)
    with col2:
        st.plotly_chart(fig_test, use_container_width=True)
    with col3:
        st.plotly_chart(fig_loss, use_container_width=True)

    st.markdown("#### All 5 Runs Accuracy Comparison")
    compare_df = pd.DataFrame(
        {
            "Run": list(TEAM_RUNS.keys()),
            "Final Accuracy (%)": [v["final_accuracy"] for v in TEAM_RUNS.values()],
        }
    ).sort_values("Final Accuracy (%)", ascending=False)

    fig_compare = go.Figure(
        go.Bar(
            x=compare_df["Run"],
            y=compare_df["Final Accuracy (%)"],
            marker_color=[
                PALETTE["firebrick"],
                PALETTE["orange"],
                PALETTE["sienna"],
                PALETTE["saddle"],
                PALETTE["silver"],
            ],
            text=[f"{v}%" for v in compare_df["Final Accuracy (%)"]],
            textposition="outside",
        )
    )
    fig_compare.update_layout(
        plot_bgcolor="#FBF7F2",
        paper_bgcolor="#FBF7F2",
        yaxis=dict(range=[85, 94], gridcolor="#E6D6EC", title="Accuracy (%)"),
        xaxis=dict(title="MLflow Run"),
        height=380,
        margin=dict(l=20, r=20, t=30, b=80),
    )
    st.plotly_chart(fig_compare, use_container_width=True)

    st.info(
        "💡 In the live MLflow UI (`python -m mlflow ui`), each run shows the same three charts: "
        "`final_accuracy` (bar), `test_accuracy` (line), and `train_loss` (line), plus the `fashion_model` artifact."
    )
