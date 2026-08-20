import numpy as np 
import pandas as pd 
import torch 
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(4)

def create_sequence(data: np.ndarray, seq_len: int = 168, stride: int = 4):

  X, y = [], []
  for i in range(0, len(data) - seq_len, stride):
        X.append(data[i:i+seq_len])
        y.append(data[i+seq_len][0])
  return torch.tensor(np.array(X), dtype=torch.float32), torch.tensor(np.array(y), dtype=torch.float32)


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


def train_and_evaluate(features: np.ndarray, seq_len: int = 168):
    n = len(features)
    train_end, val_end = int(n * 0.7), int(n * 0.85)
    train_data, val_data, test_data = features[:train_end], features[train_end:val_end], features[val_end:]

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

    baseline_pred = X_test[:, -1, 0]
    baseline_mse = mean_squared_error(y_test, baseline_pred)
    print(f"Naive Persistence Baseline MSE (scaled): {baseline_mse:.5f}")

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
        predictions = model(X_test).cpu().numpy()

    y_test_real = inverse_target(y_test.numpy(), scaler, features.shape[1])
    pred_real = inverse_target(predictions, scaler, features.shape[1])
    baseline_real = inverse_target(baseline_pred.numpy(), scaler, features.shape[1])

    metrics = {
        "rmse": np.sqrt(mean_squared_error(y_test_real, pred_real)),
        "mae": mean_absolute_error(y_test_real, pred_real),
        "r2": r2_score(y_test_real, pred_real),
        "baseline_rmse": np.sqrt(mean_squared_error(y_test_real, baseline_real)),
    }
    return model, scaler, y_test_real, pred_real, metrics

if __name__ == "__main__":
    df = pd.read_csv("merged_dataset.csv")
    FEATURE_COLS = ['Consumption_MW', 'Solar_MW', 'hour_sin', 'hour_cos',
                    'dow_sin', 'dow_cos', 'month_sin', 'month_cos']
    features = df[FEATURE_COLS].values

    print("Training PyTorch EnergyLSTM...")
    model, scaler, y_test_real, pred_real, metrics = train_and_evaluate(features)

    print("\n--- Model Results ---")
    print(f"LSTM RMSE: {metrics['rmse']:.2f} MW")
    print(f"LSTM MAE: {metrics['mae']:.2f} MW")
    print(f"LSTM R²: {metrics['r2']:.4f}")
    print(f"Naive Baseline RMSE: {metrics['baseline_rmse']:.2f} MW")