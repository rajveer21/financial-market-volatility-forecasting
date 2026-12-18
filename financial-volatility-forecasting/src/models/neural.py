"""LSTM and GRU forecasting models."""
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class RNNForecaster(nn.Module):
    def __init__(self, cell="lstm", hidden=32):
        super().__init__()
        recurrent_layer = nn.LSTM if cell.lower() == "lstm" else nn.GRU
        self.rnn = recurrent_layer(1, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        output, _ = self.rnn(x)
        return self.head(output[:, -1, :])


def make_windows(values, targets, origins, sequence_length):
    x = np.stack([
        values[origin - sequence_length + 1:origin + 1] for origin in origins
    ])
    y = targets[origins]
    return (
        torch.tensor(x, dtype=torch.float32).unsqueeze(-1),
        torch.tensor(y, dtype=torch.float32).unsqueeze(-1),
    )


def make_loader(x, y, seed, batch_size=32):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        TensorDataset(x, y), batch_size=batch_size,
        shuffle=True, generator=generator
    )


def train_one_epoch(model, optimizer, loader):
    model.train()
    for x_batch, y_batch in loader:
        x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
        optimizer.zero_grad()
        F.mse_loss(model(x_batch), y_batch).backward()
        optimizer.step()


def fit_with_early_stopping(
    cell, x_train, y_train, x_val, y_val, seed, max_epochs=80, patience=8
):
    torch.manual_seed(seed)
    model = RNNForecaster(cell).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = make_loader(x_train, y_train, seed)
    x_val, y_val = x_val.to(DEVICE), y_val.to(DEVICE)
    best_loss, best_epoch, best_state = float("inf"), 0, None

    for epoch in range(1, max_epochs + 1):
        train_one_epoch(model, optimizer, loader)
        model.eval()
        with torch.no_grad():
            validation_loss = F.mse_loss(model(x_val), y_val).item()
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid model state.")
    model.load_state_dict(best_state)
    return model.eval(), best_epoch


def fit_fixed_epochs(cell, x, y, epochs, seed):
    torch.manual_seed(seed)
    model = RNNForecaster(cell).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = make_loader(x, y, seed)
    for _ in range(epochs):
        train_one_epoch(model, optimizer, loader)
    return model.eval()


def predict(model, x):
    model.eval()
    with torch.no_grad():
        return model(x.to(DEVICE)).squeeze(-1).cpu().numpy()
