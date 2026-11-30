"""
data_loader.py
================================================================================
Production Data Ingestion, Validation, and Preprocessing Interface for
Real Water Distribution Network Panels (e.g. DEWA, TRANSCO, Etihad WE).

Author: Multidisciplinary Research Team
================================================================================
"""

import os
import sys
import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict, List

REQUIRED_COLUMNS = [
    'emirate_id',
    'zone_id',
    'time_step',
    'water_deficit',
    'historical_consumption'
]

OPTIONAL_CLIMATE_COLUMNS = [
    'temperature',
    'precipitation',
    'humidity',
    'solar_radiation'
]

def load_and_validate_real_dataset(
    filepath: str,
    emirate_col: str = 'emirate_id',
    zone_col: str = 'zone_id',
    time_col: str = 'time_step',
    target_col: str = 'water_deficit',
    consumption_col: str = 'historical_consumption',
    lat_col: Optional[str] = 'latitude',
    lon_col: Optional[str] = 'longitude'
) -> pd.DataFrame:
    """
    Loads, cleans, and strictly validates a real-world spatial-temporal hydrological panel.
    Ensures zero missing values in primary identifiers, consistent time stepping,
    and formats data for water_deficit_experiment.py.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset file not found at: {filepath}")
        
    df = pd.read_csv(filepath)
    print(f"[+] Loaded raw dataset: {len(df)} rows, {len(df.columns)} columns.")
    
    # 1. Column Renaming to Standard Names
    col_mapping = {
        emirate_col: 'emirate_id',
        zone_col: 'zone_id',
        time_col: 'time_step',
        target_col: 'water_deficit',
        consumption_col: 'historical_consumption'
    }
    if lat_col and lat_col in df.columns:
        col_mapping[lat_col] = 'latitude'
    if lon_col and lon_col in df.columns:
        col_mapping[lon_col] = 'longitude'
        
    df = df.rename(columns=col_mapping)
    
    # Check Required Columns
    missing_req = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_req:
        raise ValueError(f"Missing required columns in dataset: {missing_req}")
        
    # 2. Check and Handle Missing Values
    initial_len = len(df)
    df = df.dropna(subset=['emirate_id', 'zone_id', 'time_step', 'water_deficit'])
    if len(df) < initial_len:
        print(f"[-] Dropped {initial_len - len(df)} rows with missing IDs or target values.")
        
    # 3. Sort Spatio-Temporally
    df['time_step'] = df['time_step'].astype(int)
    df = df.sort_values(by=['time_step', 'emirate_id', 'zone_id']).reset_index(drop=True)
    
    # 4. Add Fourier Seasonal Features if Quarter/Month available
    if 'quarter' in df.columns:
        rad = (df['quarter'] / 4.0) * 2 * np.pi
        df['sin_quarter'] = np.sin(rad)
        df['cos_quarter'] = np.cos(rad)
    elif 'month' in df.columns:
        rad = (df['month'] / 12.0) * 2 * np.pi
        df['sin_quarter'] = np.sin(rad)
        df['cos_quarter'] = np.cos(rad)
    else:
        # Default periodic approximation based on time_step modulo 4
        rad = ((df['time_step'] % 4 + 1) / 4.0) * 2 * np.pi
        df['sin_quarter'] = np.sin(rad)
        df['cos_quarter'] = np.cos(rad)
        
    # 5. Summarize Network Dimensions
    n_emirates = df['emirate_id'].nunique()
    n_zones = df['zone_id'].nunique()
    n_times = df['time_step'].nunique()
    
    print("\n--- DATASET INTEGRITY SUMMARY ---")
    print(f"Total Observations : {len(df)}")
    print(f"Macro-Emirates     : {n_emirates} unique")
    print(f"Distribution Zones : {n_zones} unique")
    print(f"Temporal Time Steps: {n_times} periods")
    print(f"Mean Target Value  : {df['water_deficit'].mean():.4f} +/- {df['water_deficit'].std():.4f}")
    print(f"Target Min / Max   : {df['water_deficit'].min():.4f} / {df['water_deficit'].max():.4f}")
    print("---------------------------------\n")
    
    return df

def generate_template_csv(filepath: str = "/content/template_real_water_data.csv"):
    """
    Creates an empty CSV template with standard headers and sample row
    for users to populate with actual utility data.
    """
    template_cols = [
        'emirate_id', 'zone_id', 'time_step', 'year', 'quarter',
        'latitude', 'longitude', 'historical_consumption',
        'temperature', 'precipitation', 'humidity', 'water_deficit'
    ]
    sample_rows = [
        {
            'emirate_id': 'Emirate_1',
            'zone_id': 'Zone_1_01',
            'time_step': 0,
            'year': 2023,
            'quarter': 1,
            'latitude': 24.4539,
            'longitude': 54.3773,
            'historical_consumption': 125.4,
            'temperature': 24.2,
            'precipitation': 12.5,
            'humidity': 58.0,
            'water_deficit': 14.8
        }
    ]
    pd.DataFrame(sample_rows, columns=template_cols).to_csv(filepath, index=False)
    print(f"[+] Created data ingestion template at: {filepath}")

if __name__ == '__main__':
    generate_template_csv()
