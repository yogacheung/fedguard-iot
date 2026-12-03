"""
Dataset loaders for IoT Network Traffic.
Supports loading actual datasets (like N-BaIoT) if provided, 
or generating synthetic normal/attack traffic for simulation and testing.
"""

import logging
from pathlib import Path
from typing import Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


class SyntheticIoTDataset:
    """
    Generates synthetic IoT network traffic features matching 
    a typical 28-feature representation (e.g. packet sizes, inter-arrival times).
    """
    def __init__(self, num_features: int = 28):
        self.num_features = num_features

    def generate_normal_traffic(self, num_samples: int = 10000) -> np.ndarray:
        """Generate normal IoT background traffic (e.g., periodic MQTT keep-alives)."""
        # Base features
        base = np.random.normal(loc=0.5, scale=0.1, size=(num_samples, self.num_features))
        
        # Add periodic patterns for inter-arrival times (simulating keep-alives)
        base[:, 0] += np.sin(np.linspace(0, 100, num_samples)) * 0.1
        
        # Ensure non-negative
        return np.clip(base, 0.0, 1.0)

    def generate_attack_traffic(self, attack_type: str, num_samples: int = 100) -> np.ndarray:
        """Generate specific attack traffic patterns."""
        base = np.random.normal(loc=0.5, scale=0.1, size=(num_samples, self.num_features))
        
        if attack_type == "ddos":
            # High frequency, small packets
            base[:, 0:5] = np.random.normal(loc=0.01, scale=0.005, size=(num_samples, 5)) # short inter-arrival
            base[:, 5:10] = np.random.normal(loc=0.9, scale=0.05, size=(num_samples, 5))  # high packet count
            
        elif attack_type == "port_scan":
            # Iterating ports, low packet count per flow
            base[:, 10:15] = np.random.normal(loc=0.8, scale=0.1, size=(num_samples, 5)) # variance in ports
            base[:, 5:10] = np.random.normal(loc=0.1, scale=0.05, size=(num_samples, 5)) # low packet count
            
        else:
            # Generic anomaly: shift mean and increase variance
            base = np.random.normal(loc=0.8, scale=0.3, size=(num_samples, self.num_features))
            
        return np.clip(base, 0.0, 1.0)


def load_dataset(name: str = "synthetic", path: Optional[str] = None, num_samples: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load dataset and return normalized train and validation splits.
    
    Parameters
    ----------
    name : str
        Dataset name ("synthetic", "n-baiot", "ton-iot")
    path : str, optional
        Path to CSV file if loading real data
    num_samples : int
        Number of normal samples to generate if synthetic
        
    Returns
    -------
    x_train, x_val (numpy arrays)
    """
    if name.lower() == "synthetic" or not path:
        logger.info(f"Generating synthetic dataset with {num_samples} samples")
        generator = SyntheticIoTDataset()
        data = generator.generate_normal_traffic(num_samples)
    else:
        logger.info(f"Loading {name} dataset from {path}")
        try:
            df = pd.read_csv(path)
            # Assuming last column is label, we only want normal traffic (label=0) for autoencoder training
            if 'label' in df.columns:
                df = df[df['label'] == 0]
                df = df.drop(columns=['label'])
            data = df.values
        except Exception as e:
            logger.error(f"Failed to load real dataset: {e}. Falling back to synthetic.")
            generator = SyntheticIoTDataset()
            data = generator.generate_normal_traffic(num_samples)

    # Normalize data
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data)
    
    # Split 80/20 train/validation
    x_train, x_val = train_test_split(data_scaled, test_size=0.2, random_state=42)
    
    return x_train, x_val
