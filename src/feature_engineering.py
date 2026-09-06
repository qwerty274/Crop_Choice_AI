"""
Crop Choice AI - Agronomic Feature Engineering Module
Generates domain-specific interaction and ratio features from soil chemical properties and micro-climate parameters.
"""

import pandas as pd
import numpy as np

RAW_FEATURE_NAMES = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
ENGINEERED_FEATURE_NAMES = ['NPK_total', 'N_P_ratio', 'N_K_ratio', 'P_K_ratio', 'temp_humidity', 'rainfall_humidity']
ALL_FEATURE_NAMES = RAW_FEATURE_NAMES + ENGINEERED_FEATURE_NAMES

def add_engineered_features(data, eps=1e-6):
    """
    Applies agronomic feature engineering to raw input features.
    
    Parameters:
    -----------
    data : dict or pd.DataFrame
        Input containing 'N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall'
    eps : float
        Epsilon constant to prevent division by zero in ratios (default: 1e-6)
        
    Returns:
    --------
    pd.DataFrame with all 13 features ordered deterministically:
    ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall',
     'NPK_total', 'N_P_ratio', 'N_K_ratio', 'P_K_ratio', 'temp_humidity', 'rainfall_humidity']
    """
    if isinstance(data, dict):
        df = pd.DataFrame([data])
    elif isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        raise TypeError("Input must be a dictionary or a pandas DataFrame.")

    # 1. Total Macronutrient Availability (NPK_total)
    # Measures overall chemical fertility level of the soil.
    df['NPK_total'] = df['N'] + df['P'] + df['K']

    # 2. Nitrogen-to-Phosphorus Ratio (N_P_ratio)
    # Indicates vegetative foliage growth potential relative to root establishment.
    df['N_P_ratio'] = df['N'] / (df['P'] + eps)

    # 3. Nitrogen-to-Potassium Ratio (N_K_ratio)
    # Measures vegetative growth vs disease/drought stress tolerance balance.
    df['N_K_ratio'] = df['N'] / (df['K'] + eps)

    # 4. Phosphorus-to-Potassium Ratio (P_K_ratio)
    # Measures reproductive/root encouragement relative to osmotic water regulation.
    df['P_K_ratio'] = df['P'] / (df['K'] + eps)

    # 5. Hydro-Thermal Interaction Index (temp_humidity)
    # Captures evapotranspiration potential and atmospheric thermal comfort.
    df['temp_humidity'] = df['temperature'] * df['humidity']

    # 6. Micro-Climate Moisture Retention Index (rainfall_humidity)
    # Measures combined precipitation and ambient moisture saturation.
    df['rainfall_humidity'] = df['rainfall'] * df['humidity']

    # Reorder columns to ensure exact deterministic ordering
    return df[ALL_FEATURE_NAMES]
