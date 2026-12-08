import torch
import torch.optim as optim
import numpy as np
import os
import sys
import pandas as pd

sys.path.append('src')
from preprocess import load_light_curve, create_windows
from vae import VAE

def train():
    all_files = []
    # Hunt for FITS or CSV files anywhere inside the data folder
    for root, dirs, files in os.walk('data'): 
        for file in files:
            if file.endswith('.fits') or file.endswith('.csv'):
                if 'labels' not in file.lower():
                    all_files.append(os.path.join(root, file))
    
    if not all_files:
        print("❌ CRITICAL ERROR: No .fits or .csv files found.")
        return
        
    # Take only the first 50 files to keep training fast
    files_to_train = all_files[:50]
    print(f"✅ Found {len(all_files)} data files. Training on the first {len(files_to_train)}...")
    
    all_windows = []
    
    for i, f in enumerate(files_to_train):
        if i % 10 == 0:
            print(f"  Processing file {i+1}/{len(files_to_train)}: {os.path.basename(f)}")
        try:
            time, flux = load_light_curve(f)
            if len(flux) >= 1000:
                all_windows.append(create_windows(time, flux))
        except Exception as e:
            print(f"  Skipped {os.path.basename(f)}: {e}")
            continue
    
    if not all_windows:
        print("No valid windows found in the data files.")
        return
    
    windows = np.vstack(all_windows)
    print(f"Total training windows extracted: {len(windows)}")
    
    # --- TRAIN THE VAE ---
    tensor_windows = torch.tensor(windows, dtype=torch.float32).unsqueeze(1)
    model = VAE(seq_len=1000)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    def loss_function(recon_x, x, mu, logvar):
        MSE = torch.mean((recon_x - x)**2)
        KLD = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return MSE + 0.1 * KLD
    
    print("Training VAE for 10 epochs (this will take 1-3 minutes)...")
    model.train()
    for epoch in range(10):
        optimizer.zero_grad()
        recon, mu, logvar = model(tensor_windows)
        loss = loss_function(recon, tensor_windows, mu, logvar)
        loss.backward()
        optimizer.step()
        print(f"  Epoch {epoch+1}/10 | Loss: {loss.item():.6f}")
    
    # --- SAVE THE MODEL ---
    os.makedirs('models', exist_ok=True)
    torch.save(model.state_dict(), 'models/vae_model.pth')
    print("✅ Model saved to models/vae_model.pth")

if __name__ == "__main__":
    train()