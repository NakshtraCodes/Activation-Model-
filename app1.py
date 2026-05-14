# =========================================================
# 🌌 LEARN ML : PRO EDITION V12.0 (THE ACTIVATION UNIVERSE)
# Ultra-Premium | Neural Intelligence | 3D Interactive
# =========================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, r2_score

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Learn ML Activation Universe",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# 3D DIMENSIONAL CSS (V12.0)
# =========================================================

st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Sora:wght@300;500;700;800&display=swap" rel="stylesheet">
<style>
    /* Premium Arctic Minimalist Light Theme */
    :root {
        --bg-color: #F8FAFC;
        --sidebar-bg: #FFFFFF;
        --accent-primary: #4F46E5; /* Indigo */
        --accent-secondary: #0EA5E9; /* Sky Blue */
        --text-main: #000000;
        --text-muted: #000000;
        --card-bg: #FFFFFF;
        --card-border: rgba(226, 232, 240, 0.8);
    }

    .stApp {
        background: var(--bg-color);
        background-image: 
            radial-gradient(at 0% 0%, rgba(79, 70, 229, 0.03) 0px, transparent 50%),
            radial-gradient(at 100% 100%, rgba(14, 165, 233, 0.03) 0px, transparent 50%);
        font-family: 'Outfit', sans-serif;
        color: #000000;
    }
    
    .bento-card {
        background: var(--card-bg);
        border: 1px solid var(--card-border);
        border-radius: 24px;
        padding: 32px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -2px rgba(0, 0, 0, 0.05);
        margin-bottom: 24px;
        transition: all 0.3s ease;
    }
    
    .bento-card:hover { 
        transform: translateY(-4px);
        box-shadow: 0 20px 25px -5px rgba(0, 0, 0, 0.05), 0 8px 10px -6px rgba(0, 0, 0, 0.05);
        border-color: rgba(79, 70, 229, 0.2);
    }

    h1 {
        font-family: 'Sora', sans-serif;
        font-weight: 800 !important;
        color: #000000 !important;
        letter-spacing: -0.03em !important;
        line-height: 1.2 !important;
    }
    
    h2, h3 { 
        color: #000000 !important; 
        font-family: 'Sora', sans-serif;
        font-weight: 700 !important;
        letter-spacing: -0.02em;
    }

    .formula-card {
        background: #F1F5F9;
        border: 1px dashed #CBD5E1;
        padding: 24px;
        border-radius: 16px;
        text-align: center;
        font-family: 'Sora';
        font-size: 1.5rem;
        font-weight: 700;
        margin: 20px 0;
        color: #000000;
    }
    
    .pro-tag {
        background: #EEF2FF;
        color: #000000;
        padding: 6px 12px;
        border-radius: 8px;
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* Sidebar Styling - Force high contrast */
    section[data-testid="stSidebar"] {
        background-color: var(--sidebar-bg) !important;
        border-right: 1px solid #E2E8F0;
    }
    
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
    section[data-testid="stSidebar"] label {
        color: #000000 !important;
        font-weight: 600 !important;
    }

    /* Radio button custom styling */
    div[data-testid="stRadio"] label {
        background: #F1F5F9;
        padding: 10px 16px;
        border-radius: 12px;
        margin-bottom: 8px;
        transition: all 0.3s ease;
        border: 1px solid transparent;
        width: 100%;
    }
    
    div[data-testid="stRadio"] label:hover {
        background: #E2E8F0;
        border-color: var(--accent-primary);
    }
    
    div[data-testid="stRadio"] label[data-selected="true"] {
        background: #EEF2FF !important;
        border-color: var(--accent-primary) !important;
    }

    /* Feature Badge */
    .feature-badge {
        display: inline-block;
        padding: 4px 12px;
        background: rgba(0, 0, 0, 0.05);
        color: #000000;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 700;
        margin-bottom: 12px;
        text-transform: uppercase;
        letter-spacing: 0.1em;
    }

    /* Plotly Background fix for light mode */
    .js-plotly-plot .plotly .main-svg {
        background: transparent !important;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# =========================================================
# ACTIVATION MATH CORE
# =========================================================

def sigmoid(x): return 1 / (1 + np.exp(-x))
def d_sigmoid(x): s = sigmoid(x); return s * (1 - s)

def relu(x): return np.maximum(0, x)
def d_relu(x): return np.where(x > 0, 1, 0)

def tanh(x): return np.tanh(x)
def d_tanh(x): return 1 - np.tanh(x)**2

def leaky_relu(x, alpha=0.1): return np.where(x > 0, x, alpha * x)
def d_leaky_relu(x, alpha=0.1): return np.where(x > 0, 1, alpha)

# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    st.markdown("""
        <div style="text-align: center; padding-bottom: 20px;">
            <div style="background: linear-gradient(135deg, #4F46E5, #0EA5E9); width: 70px; height: 70px; border-radius: 18px; margin: 0 auto; display: flex; align-items: center; justify-content: center; box-shadow: 0 10px 15px -3px rgba(79, 70, 229, 0.3);">
                <span style="color: white; font-size: 2rem; font-weight: 800;">🧬</span>
            </div>
            <h1 style="font-size: 1.4rem !important; margin-top: 15px; color: #000000 !important;">NeuralCore AI</h1>
            <p style="font-size: 0.8rem; color: #000000; font-weight: 600;">Intelligence Refined</p>
        </div>
    """, unsafe_allow_html=True)
    st.divider()
    page = st.radio("MODULE NAVIGATOR", ["⚡ Activation Explorer", "📈 Gradient Lab", "🧠 Neural Simulation", "🔬 Theoretical Deep-Dive"])
    st.divider()

# =========================================================
# PAGE 1: ACTIVATION EXPLORER
# =========================================================

if page == "⚡ Activation Explorer":
    st.markdown('<div class="feature-badge">Module 01</div>', unsafe_allow_html=True)
    st.title("Neural Activation Explorer")
    st.markdown("##### Visualizing the Decision Boundaries of Artificial Neurons")
    st.write("Activation functions are the 'gatekeepers' of information in a neural network. They decide whether a neuron should fire or stay silent, providing the crucial non-linearity needed to solve complex problems.")
    st.divider()
    
    c_ctrl, c_viz = st.columns([1, 2])
    with c_ctrl:
        st.markdown('<div class="bento-card">', unsafe_allow_html=True)
        st.subheader("⚙️ Function Config")
        f = st.selectbox("Select Function", ["Sigmoid", "ReLU", "Tanh", "Leaky ReLU"])
        
        info_dict = {
            "Sigmoid": {
                "F": "σ(x) = 1 / (1 + e⁻ˣ)", 
                "I": "Squashes inputs to (0, 1). Perfect for probability prediction.",
                "Ex": "Binary classification tasks.",
                "Analogy": "A dimmer switch for a light bulb.",
                "Tip": "Avoid in deep networks due to 'Vanishing Gradient'—the gradient becomes too small for the model to learn."
            },
            "ReLU": {
                "F": "f(x) = max(0, x)", 
                "I": "The industry standard. Filters out negative noise efficiently.",
                "Ex": "CNNs and Deep Feed-forward networks.",
                "Analogy": "A safety gate that only lets positive energy pass through.",
                "Tip": "Watch out for 'Dying ReLU' where neurons permanently output zero if they get stuck in negative territory."
            },
            "Tanh": {
                "F": "tanh(x) = (eˣ - e⁻ˣ) / (eˣ + e⁻ˣ)", 
                "I": "Zero-centered version of Sigmoid. Ranges from -1 to 1.",
                "Ex": "Recurrent Neural Networks (RNNs).",
                "Analogy": "A tug-of-war rope that can go both left (-1) and right (+1).",
                "Tip": "Usually performs better than Sigmoid because it centers the data around zero."
            },
            "Leaky ReLU": {
                "F": "f(x) = max(αx, x)", 
                "I": "A ReLU variant that allows a small gradient for negative values.",
                "Ex": "Generative Adversarial Networks (GANs).",
                "Analogy": "A small leak in a dam that keeps a tiny bit of water flowing.",
                "Tip": "Fixes the 'Dying ReLU' problem by ensuring no neuron ever truly 'dies'."
            }
        }
        sel = info_dict[f]
        st.markdown(f'<div class="formula-card">{sel["F"]}</div>', unsafe_allow_html=True)
        st.write(f"**Concept:** {sel['I']}")
        st.info(f"💡 **Analogy:** {sel['Analogy']}")
        st.warning(f"⚡ **Pro-Tip:** {sel['Tip']}")
        st.markdown('</div>', unsafe_allow_html=True)
        
    with c_viz:
        st.markdown('<div class="bento-card">', unsafe_allow_html=True)
        st.subheader(f"{f} Visualization")
        x = np.linspace(-10, 10, 200)
        if f == "Sigmoid": y = sigmoid(x)
        elif f == "ReLU": y = relu(x)
        elif f == "Tanh": y = tanh(x)
        else: y = leaky_relu(x)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=x, y=y, mode='lines', line=dict(color='#4F46E5', width=4), name=f))
        fig.update_layout(template="plotly_white", height=500, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("### 🌟 Module Highlights")
    col1, col2, col3 = st.columns(3)
    col1.metric("Non-Linearity", "100%", "Essential")
    col2.metric("Gradient Flow", "Optimal", "Calculated")
    col3.metric("Computation", "Low Latency", "Verified")

# =========================================================
# PAGE 2: GRADIENT LAB (DERIVATIVES)
# =========================================================

elif page == "📈 Gradient Lab":
    st.markdown('<div class="feature-badge">Module 02</div>', unsafe_allow_html=True)
    st.title("The Gradient Laboratory")
    st.markdown("##### Analyzing Learning Dynamics via Mathematical Derivatives")
    st.write("Gradients tell us *how much* to change a model's weights to reduce error. Without healthy gradients, a model cannot 'learn' from its mistakes.")
    st.divider()
    
    st.markdown('<div class="bento-card">', unsafe_allow_html=True)
    st.subheader("🎯 Feature: Gradient Analytics")
    f_grad = st.radio("Select Target Function", ["Sigmoid", "ReLU", "Tanh", "Leaky ReLU"], horizontal=True)
    st.write("**Core Insight:** The gradient (derivative) indicates the learning velocity. A zero gradient leads to the 'Vanishing Gradient' plateau.")
    
    x_g = np.linspace(-5, 5, 200)
    if f_grad == "Sigmoid": y_g = d_sigmoid(x_g)
    elif f_grad == "ReLU": y_g = d_relu(x_g)
    elif f_grad == "Tanh": y_g = d_tanh(x_g)
    else: y_g = d_leaky_relu(x_g)
    
    fig_g = go.Figure()
    fig_g.add_trace(go.Scatter(x=x_g, y=y_g, mode='lines', line=dict(color='#0EA5E9', width=3, dash='dot'), name="Derivative"))
    fig_g.update_layout(template="plotly_white", height=500, title=f"Derivative Analysis of {f_grad}")
    st.plotly_chart(fig_g, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# =========================================================
# PAGE 3: NEURAL SIMULATION
# =========================================================

elif page == "🧠 Neural Simulation":
    st.markdown('<div class="feature-badge">Module 03</div>', unsafe_allow_html=True)
    st.title("Live Neuron Simulation")
    st.markdown("##### Real-time Computation of a Single Synaptic Unit")
    st.write("Adjust weights, biases, and inputs to see how a neuron processes raw data into a triggered activation signal.")
    st.divider()
    
    st.markdown('<div class="bento-card">', unsafe_allow_html=True)
    st.subheader("🔬 Feature: Synaptic Computation")
    c_s1, c_s2 = st.columns([1, 1.5])
    with c_s1:
        st.subheader("Neuron Inputs")
        val = st.number_input("Input Signal (x)", value=2.0)
        weight = st.slider("Synaptic Weight (w)", -2.0, 2.0, 0.8)
        bias = st.slider("Neuron Bias (b)", -5.0, 5.0, 0.0)
        z = (val * weight) + bias
        st.write(f"**Pre-Activation (z) = {z:.2f}**")
        
    with c_s2:
        st.subheader("Activation Output")
        act_f = st.selectbox("Activation Choice", ["Sigmoid", "ReLU", "Tanh"])
        if act_f == "Sigmoid": res = sigmoid(z)
        elif act_f == "ReLU": res = relu(z)
        else: res = tanh(z)
        
        st.markdown(f"""
            <div style="background: linear-gradient(135deg, rgba(0, 242, 255, 0.1), rgba(112, 0, 255, 0.1)); border: 2px solid #00f2ff; border-radius: 30px; padding: 60px; text-align: center;">
                <p style="color: #64748b; letter-spacing: 5px;">NEURON FIRED</p>
                <h1 style="font-size: 7rem !important; margin: 0;">{res:.2f}</h1>
            </div>
        """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# =========================================================
# PAGE 4: THEORETICAL DEEP-DIVE
# =========================================================

elif page == "🔬 Theoretical Deep-Dive":
    st.markdown('<div class="feature-badge">Module 04</div>', unsafe_allow_html=True)
    st.title("Neural Theory Terminal")
    st.markdown("##### In-depth Analysis of Architectural Optimization")
    st.write("Explore the deep mathematical reasoning behind modern neural architectures and the history of activation function evolution.")
    st.divider()
    
    st.markdown('<div class="bento-card">', unsafe_allow_html=True)
    st.subheader("📚 Feature: Architectural Insights")
    st.subheader("1. The Role of Non-Linearity")
    st.write("""
    Without an activation function, a neural network is just a series of linear transformations—no matter how many layers you add, it will still behave like a single linear regression model. 
    **Non-linearity** allows the network to learn complex mappings (like edges in images or intent in speech) that a straight line cannot capture.
    """)
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('<div class="bento-card">', unsafe_allow_html=True)
    st.subheader("2. Solving the Vanishing Gradient")
    st.write("""
    In deep networks, gradients are multiplied layer by layer. If you use **Sigmoid** or **Tanh**, their derivatives are always less than 1 (and near-zero at extremes). 
    As this signal travels back through many layers, it 'vanishes', effectively stopping the early layers from learning. This is why **ReLU** (with a constant derivative of 1 for positive values) revolutionized deep learning.
    """)
    st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown("<div style='text-align: center; color: #475569; font-size: 0.7rem;'>// LEARN_ML_ACTIVATION_V12.0 // NEURAL_KERNEL_ACTIVE //</div>", unsafe_allow_html=True)