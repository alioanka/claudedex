"""PyTorch members of the ensemble.

The only place torch is imported: it is optional in the image and costs several
hundred MB, so `ensemble_model` loads this module only when a trained network
exists or is being trained.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class LSTMPricePredictor(nn.Module):
    """LSTM model for price movement prediction"""
    
    def __init__(self, input_dim: int = 82, hidden_dim: int = 256, num_layers: int = 3, dropout: float = 0.3):
        # input_dim defaults to the canonical 82-feature contract
        # (ENSEMBLE_FEATURE_NAMES). Must match extract_features() / the fitted
        # scaler width, or load_state_dict on a trained checkpoint mismatches.
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_dim, 
            hidden_dim, 
            num_layers, 
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            hidden_dim * 2,  # Bidirectional
            num_heads=8,
            dropout=dropout
        )
        
        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 3)  # 3 outputs: pump_prob, rug_prob, expected_return
        )
        
    def forward(self, x):
        # LSTM forward pass
        lstm_out, _ = self.lstm(x)
        
        # Apply attention
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        
        # Take the last output
        last_output = attn_out[:, -1, :]
        
        # Fully connected layers
        output = self.fc(last_output)
        
        # Apply sigmoid to probabilities, leave expected return as is
        output[:, :2] = torch.sigmoid(output[:, :2])
        
        return output

class TransformerPredictor(nn.Module):
    """Transformer model for pattern recognition"""
    
    def __init__(self, input_dim: int = 82, d_model: int = 256, nhead: int = 8, num_layers: int = 4):
        # input_dim defaults to the canonical 82-feature contract — see
        # LSTMPricePredictor note above.
        super().__init__()

        self.input_projection = nn.Linear(input_dim, d_model)
        self.positional_encoding = nn.Parameter(torch.randn(1, 100, d_model))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=1024,
            dropout=0.2,
            activation='gelu'
        )
        
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 3)
        )
        
    def forward(self, x):
        # Project input to d_model dimensions
        x = self.input_projection(x)
        
        # Add positional encoding
        seq_len = x.size(1)
        x = x + self.positional_encoding[:, :seq_len, :]
        
        # Transformer encoding
        x = x.transpose(0, 1)  # Transformer expects seq_len first
        encoded = self.transformer(x)
        
        # Global average pooling
        pooled = encoded.mean(dim=0)
        
        # Classification
        output = self.classifier(pooled)
        output[:, :2] = torch.sigmoid(output[:, :2])
        
        return output


_NETWORKS = {'lstm': LSTMPricePredictor, 'transformer': TransformerPredictor}


def load_network(name: str, path) -> nn.Module:
    model = _NETWORKS[name]()
    # weights_only: a checkpoint must not be able to execute code.
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    model.eval()
    return model


def save_network(model: nn.Module, path) -> None:
    torch.save(model.state_dict(), path)


def run_network(model: nn.Module, sequence) -> tuple:
    """(pump, rug, return) for one (1, T, F) input."""
    with torch.no_grad():
        out = model(torch.as_tensor(np.asarray(sequence), dtype=torch.float32))
    return out[0][0].item(), out[0][1].item(), out[0][2].item()


def train_network(name: str, X, y, epochs: int = 50) -> nn.Module:
    """Fit on single-step sequences. y columns: pump, rug, return."""
    X = torch.as_tensor(np.asarray(X), dtype=torch.float32)
    y = torch.as_tensor(np.asarray(y, dtype=np.float32))
    model = _NETWORKS[name](input_dim=X.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    loader = DataLoader(TensorDataset(X.unsqueeze(1), y), batch_size=32, shuffle=True)
    model.train()
    for _ in range(epochs):
        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            criterion(model(batch_X), batch_y).backward()
            optimizer.step()
    model.eval()
    return model
