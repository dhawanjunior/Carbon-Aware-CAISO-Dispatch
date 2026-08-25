import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from S2_preprocessing import run as run_preprocessing, FEATURE_COLS, OUTPUT_DIR

torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(4)

LSTM_RESULTS_CSV = os.path.join(OUTPUT_DIR, "lstm_results.csv")
LSTM_FORECAST_NPZ = os.path.join(OUTPUT_DIR, "lstm_forecast.npz")


def create_sequence(data: np.ndarray, seq_len: int = 168, stride: int = 4):
    X, y = [], []
    for i in range(0, len(data) - seq_len, stride):
        X.append(data[i : i + seq_len])
        y.append(data[i + seq_len][0])
    return torch.tensor(np.array(X), dtype=torch.float32), torch.tensor(
        np.array(y), dtype=torch.float32
    )


class EnergyLSTM(nn.Module):
    def __init__(self, input_size: int = 8, hidden_size: int = 32, num_layers: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze()


def inverse_target(scaled_vals: np.ndarray, scaler: MinMaxScaler, n_features: int):
    dummy = np.zeros((len(scaled_vals), n_features))
    dummy[:, 0] = scaled_vals
    return scaler.inverse_transform(dummy)[:, 0]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    return {
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAE": mean_absolute_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


def train_and_evaluate(features: np.ndarray, seq_len: int = 168):
    n = len(features)
    train_end, val_end = int(n * 0.7), int(n * 0.85)
    train_data, val_data, test_data = (
        features[:train_end], features[train_end:val_end], features[val_end:],
    )

    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_data)
    val_scaled = scaler.transform(val_data)
    test_scaled = scaler.transform(test_data)

    X_train, y_train = create_sequence(train_scaled, seq_len, stride=4)
    X_val, y_val = create_sequence(val_scaled, seq_len, stride=4)
    X_test, y_test = create_sequence(test_scaled, seq_len, stride=1)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)

    model = EnergyLSTM(input_size=features.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()

    persistence_scaled = X_test[:, -1, 0].numpy()
    snaive_scaled = X_test[:, 0, 0].numpy()

    best_val_loss, patience, patience_counter, best_state = float("inf"), 5, 0, None
    for epoch in range(50):
        model.train()
        epoch_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * xb.size(0)
        epoch_loss /= len(train_loader.dataset)

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_val), y_val).item()

        if epoch % 5 == 0:
            print(f"Epoch {epoch:02d}: Train Loss = {epoch_loss:.5f} | Val Loss = {val_loss:.5f}")

        if val_loss < best_val_loss:
            best_val_loss, patience_counter, best_state = val_loss, 0, model.state_dict()
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        lstm_predictions_scaled = model(X_test).cpu().numpy()

    n_feat = features.shape[1]
    y_test_real = inverse_target(y_test.numpy(), scaler, n_feat)
    lstm_real = inverse_target(lstm_predictions_scaled, scaler, n_feat)
    persistence_real = inverse_target(persistence_scaled, scaler, n_feat)
    snaive_real = inverse_target(snaive_scaled, scaler, n_feat)

    results = {
        "Persistence (t-1)": compute_metrics(y_test_real, persistence_real),
        "Seasonal Naive (t-168)": compute_metrics(y_test_real, snaive_real),
        "PyTorch LSTM": compute_metrics(y_test_real, lstm_real),
    }
    results_df = pd.DataFrame(results).T[["RMSE", "MAE", "R2"]]

    forecast = {
        "y_test_real": y_test_real, "lstm_real": lstm_real,
        "persistence_real": persistence_real, "snaive_real": snaive_real,
    }
    return model, scaler, results_df, forecast


def run(df: pd.DataFrame = None, results_csv_path: str = LSTM_RESULTS_CSV,
        forecast_npz_path: str = LSTM_FORECAST_NPZ):
    if df is None:
        df = run_preprocessing()
    if os.path.exists(results_csv_path) and os.path.exists(forecast_npz_path):
        print("Found cached LSTM results — skipping retraining.")
        results_df = pd.read_csv(results_csv_path, index_col=0)
        forecast_npz = np.load(forecast_npz_path)
        forecast = {k: forecast_npz[k] for k in forecast_npz.files}
    else:
        print("No cached LSTM results found — training now (runs once).")
        features = df[FEATURE_COLS].values
        _, _, results_df, forecast = train_and_evaluate(features)
        results_df.to_csv(results_csv_path)
        np.savez(
            forecast_npz_path,
            y_test_real=forecast["y_test_real"], lstm_real=forecast["lstm_real"],
            persistence_real=forecast["persistence_real"], snaive_real=forecast["snaive_real"],
        )

    print("\n--- Benchmark Model Comparison ---")
    print(results_df.to_string())
    return results_df, forecast


if __name__ == "__main__":
    run()