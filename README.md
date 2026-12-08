# 🪐 ExoFinder – Generative Exoplanet Detection

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B.svg)](https://streamlit.io/)
[![Lightkurve](https://img.shields.io/badge/Lightkurve-2.6+-orange.svg)](https://lightkurve.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 📌 The Problem
NASA's TESS mission produces massive amounts of stellar light curve data. Traditional methods like Box Least Squares (BLS) are fast but miss shallow, long-period planets. Supervised Deep Learning models (like CNNs) are highly accurate but require massive, balanced labeled datasets, which are rare and expensive to create.

## 🚀 Our Solution
**ExoFinder** uses a **Variational Autoencoder (VAE)** trained *exclusively* on normal stellar light curves. When an exoplanet transits its host star, the VAE fails to reconstruct the anomalous dip in brightness. 

By measuring the **Reconstruction Error (MSE)**, ExoFinder flags high-anomaly windows as potential exoplanet candidates—**without needing a single planet label to train.**

| Anomaly Score | Meaning |
| :--- | :--- |
| 🟢 **Low Error** | Normal stellar behavior (quiet star). |
| 🔴 **High Error** | **Anomaly detected** (Potential exoplanet transit, flare, or binary). |

---

## 📸 Live Dashboard Demo

![ExoFinder Dashboard](assets/dashboard.png)
*Live inference on TESS Data via the ExoFinder Streamlit Dashboard. The red anomalies indicate potential exoplanet transits.*

---

## ✨ Key Features
- **🛰️ Live NASA Integration** – Fetches real-time TESS light curves directly from the MAST archive via `Lightkurve`.
- **🧠 Generative AI** – 1D Convolutional VAE built in PyTorch for unsupervised anomaly detection.
- **📊 Interactive UI** – Streamlit-based dashboard for researchers to visualize light curves and anomaly scores.
- **🛡️ Robust Fallback** – Graceful degradation: if NASA servers timeout, users can upload local FITS/CSV files.
- **🔍 Real-Time Vetting** – Highlights specific windows that exceed the 95th percentile anomaly threshold.

---

## 🛠️ How to Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/Vikaash19/ExoFinder.git
cd ExoFinder
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the VAE (Optional)
*(Note: A pre-trained model is already included in `models/vae_model.pth`. You can use it directly or retrain it using your local Kaggle data).*
```bash
python train_vae.py
```

### 4. Launch the Dashboard
```bash
streamlit run app.py
```