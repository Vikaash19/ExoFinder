import streamlit as st
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from preprocess import fetch_live_tess_data, load_local_light_curve, create_windows
from vae import VAE

st.set_page_config(page_title="ExoFinder", page_icon="🪐", layout="wide")
st.title("🪐 ExoFinder: Generative Exoplanet Detection")
# The caption line is removed here!

@st.cache_resource
def load_model():
    model = VAE(seq_len=1000)
    model_path = 'models/vae_model.pth'
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
        st.sidebar.success("✅ Loaded trained VAE model")
    else:
        st.sidebar.error("❌ Model not found. Run `python train_vae.py`.")
    model.eval()
    return model

model = load_model()

# --- SIDEBAR CONFIGURATION ---
st.sidebar.header("Data Source")
source_type = st.sidebar.radio(
    "Choose a source:", 
    ["🛰️ Live NASA Data (TIC ID)", "📁 Upload Local File (Fallback)"]
)

time, flux, label = None, None, ""

if source_type == "🛰️ Live NASA Data (TIC ID)":
    st.sidebar.info("Fetches real-time data from the MAST archive.")
    tic_id = st.sidebar.text_input("Enter TESS TIC ID:", "261136679")
    if st.sidebar.button("Fetch & Analyze Live Data"):
        with st.spinner("Contacting NASA..."):
            time, flux, msg = fetch_live_tess_data(tic_id)
            if time is not None:
                label = msg 
            else:
                st.sidebar.error(msg)
                st.sidebar.warning("⚠️ If NASA is slow, please switch to 'Upload Local File' below.")

elif source_type == "📁 Upload Local File (Fallback)":
    st.sidebar.info("Upload a real TESS `.fits` or `.csv` file.")
    up = st.sidebar.file_uploader("Upload File", type=["fits", "csv"])
    if up:
        ext = os.path.splitext(up.name)[1]
        temp_path = f"temp_upload{ext}"
        with open(temp_path, "wb") as f:
            f.write(up.getbuffer())
        try:
            time, flux = load_local_light_curve(temp_path)
            label = up.name
        except Exception as e:
            st.sidebar.error(f"Error reading file: {e}")

# --- ANALYSIS PIPELINE ---
if time is not None and len(flux) >= 1000:
    st.subheader(f"📈 Analysis: {label}")
    
    windows = create_windows(time, flux)
    X = torch.tensor(windows, dtype=torch.float32).unsqueeze(1)
    
    with st.spinner("Running VAE Anomaly Detection..."):
        with torch.no_grad():
            recon, _, _ = model(X)
        mse = torch.mean((X - recon)**2, dim=(1,2)).numpy()
    
    threshold = np.percentile(mse, 95)
    n_anomalies = int(np.sum(mse > threshold))
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Data Points", f"{len(flux):,}")
    col2.metric("Anomaly Windows", n_anomalies)
    col3.metric("Peak Score", f"{mse.max():.6f}")
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8))
    
    ax1.plot(time, flux, color='#1f77b4', lw=0.5)
    ax1.set_title(f"TESS Light Curve — {label}", fontweight='bold')
    ax1.set_ylabel("Normalized Flux")
    ax1.grid(alpha=0.3)
    
    centers = np.linspace(time[0], time[-1], len(mse))
    ax2.plot(centers, mse, color='#d62728', lw=0.8)
    ax2.axhline(threshold, color='black', ls='--', label=f'95th Percentile ({threshold:.6f})')
    ax2.fill_between(centers, mse, threshold, where=(mse > threshold), color='red', alpha=0.3, label='Detected Anomalies')
    ax2.set_title("VAE Reconstruction Error (Spikes = Exoplanet Candidates)", fontweight='bold')
    ax2.set_ylabel("MSE")
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    st.pyplot(fig)
    
    if n_anomalies > 0:
        st.success(f"✅ {n_anomalies} anomaly windows detected — potential exoplanet transits.")
    else:
        st.info("No significant anomalies detected.")