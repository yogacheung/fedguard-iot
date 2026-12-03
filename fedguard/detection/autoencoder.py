"""
PyTorch-based Autoencoder for IoT Anomaly Detection.
Trained on normal IoT network traffic features; high reconstruction error indicates an anomaly.
"""

import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


@dataclass
class AnomalyResult:
    """Result of an anomaly detection scan."""
    device_id: str
    timestamp: str
    score: float
    is_anomaly: bool
    features: List[float]

    def to_dict(self) -> dict:
        return {
            "device_id": self.device_id,
            "timestamp": self.timestamp,
            "score": round(self.score, 4),
            "is_anomaly": self.is_anomaly,
            "features": self.features,
        }


class IoTAutoencoder(nn.Module):
    """
    Deep Autoencoder model for IoT network traffic.
    Matches standard 28-feature sets (like N-BaIoT reduced feature sets).
    """
    def __init__(self, input_dim: int = 28):
        super().__init__()
        # Encoder: reduce dimensionality
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU()
        )
        # Decoder: reconstruct original features
        self.decoder = nn.Sequential(
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim),
            nn.Sigmoid()  # Assumes input features are normalized to [0, 1]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: encode and decode."""
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

    def anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        """Compute Mean Squared Error (MSE) reconstruction loss per sample."""
        with torch.no_grad():
            reconstructed = self.forward(x)
            mse = torch.mean((x - reconstructed) ** 2, dim=1)
        return mse


class AnomalyDetector:
    """
    Wrapper for the autoencoder to handle training and inference logic.
    """
    def __init__(self, input_dim: int = 28, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = IoTAutoencoder(input_dim=input_dim).to(self.device)
        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        
        # Load configurable threshold
        threshold_str = os.getenv("ANOMALY_THRESHOLD", "0.05")
        try:
            self.threshold = float(threshold_str)
        except ValueError:
            logger.warning(f"Invalid ANOMALY_THRESHOLD '{threshold_str}'. Using default 0.05.")
            self.threshold = 0.05

    def fit(self, data: np.ndarray, epochs: int = 50, batch_size: int = 32) -> List[float]:
        """
        Train the autoencoder on normal traffic data.
        
        Parameters
        ----------
        data : numpy array of shape (n_samples, input_dim)
        epochs : number of training epochs
        batch_size : size of training batches
        
        Returns
        -------
        List of average loss per epoch
        """
        self.model.train()
        tensor_data = torch.FloatTensor(data).to(self.device)
        dataset = TensorDataset(tensor_data, tensor_data)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        epoch_losses = []
        for epoch in range(epochs):
            total_loss = 0.0
            for batch_x, _ in dataloader:
                self.optimizer.zero_grad()
                reconstructed = self.model(batch_x)
                loss = self.criterion(reconstructed, batch_x)
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
            
            avg_loss = total_loss / len(dataloader)
            epoch_losses.append(avg_loss)
            if (epoch + 1) % 10 == 0:
                logger.debug(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.6f}")
                
        return epoch_losses

    def detect(self, sample: np.ndarray, device_id: str, timestamp: str) -> AnomalyResult:
        """
        Scan a single traffic sample and determine if it's anomalous.
        """
        self.model.eval()
        # Ensure shape (1, features)
        if len(sample.shape) == 1:
            sample = sample.reshape(1, -1)
            
        tensor_sample = torch.FloatTensor(sample).to(self.device)
        scores = self.model.anomaly_score(tensor_sample)
        score_val = scores.item()
        
        is_anomaly = score_val > self.threshold
        
        return AnomalyResult(
            device_id=device_id,
            timestamp=timestamp,
            score=score_val,
            is_anomaly=is_anomaly,
            features=sample.flatten().tolist()
        )

    def evaluate(self, data: np.ndarray) -> float:
        """Calculate average MSE on a validation set."""
        self.model.eval()
        tensor_data = torch.FloatTensor(data).to(self.device)
        with torch.no_grad():
            reconstructed = self.model(tensor_data)
            loss = self.criterion(reconstructed, tensor_data)
        return loss.item()

    def get_weights(self) -> List[np.ndarray]:
        """Get model weights as a list of NumPy arrays (for Flower FL)."""
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_weights(self, weights: List[np.ndarray]) -> None:
        """Set model weights from a list of NumPy arrays (for Flower FL)."""
        state_dict = dict(zip(self.model.state_dict().keys(), weights))
        # Convert to tensor and match device
        state_dict_tensors = {k: torch.tensor(v).to(self.device) for k, v in state_dict.items()}
        self.model.load_state_dict(state_dict_tensors, strict=True)
