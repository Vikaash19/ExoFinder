import numpy as np
import pandas as pd
import os
import lightkurve as lk

def fetch_live_tess_data(tic_id, cache_dir='data/live_cache'):
    """Fetches live TESS data from NASA."""
    os.makedirs(cache_dir, exist_ok=True)
    try:
        search_result = lk.search_lightcurve(f"TIC {tic_id}", mission="TESS")
        if len(search_result) == 0:
            return None, None, f"No TESS data found for TIC {tic_id}."
            
        lc = search_result.download(download_dir=cache_dir)
        time, flux = lc.time.value, lc.flux.value
        
        mask = np.isfinite(time) & np.isfinite(flux)
        time, flux = time[mask], flux[mask]
        flux = flux / np.median(flux)
        return time, flux, f"TIC {tic_id} (Live from NASA)"
    except Exception as e:
        return None, None, f"NASA Timeout/Error: {e}"

def load_local_light_curve(filepath):
    """Loads a local FITS or CSV file (Your Kaggle data fallback)."""
    if filepath.endswith('.fits'):
        lc = lk.read(filepath)
        time, flux = lc.time.value, lc.flux.value
    else:
        df = pd.read_csv(filepath)
        time = df['time'].values if 'time' in df.columns else df.iloc[:, 0].values
        flux = df['flux'].values if 'flux' in df.columns else df.iloc[:, 1].values
    
    mask = np.isfinite(time) & np.isfinite(flux)
    time, flux = time[mask], flux[mask]
    flux = flux / np.median(flux)
    return time, flux

def create_windows(time, flux, window_size=1000, step=500):
    windows = []
    for i in range(0, len(flux) - window_size, step):
        windows.append(flux[i:i+window_size])
    return np.array(windows)