import os
import glob
from collections.abc import Sequence

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report

import joblib

dataset = 'dataset_sol_5m_spark'
torch_set = 'model_sol_5m.pt'
scaller_set = 'scaler_sol_5m.pkl'

columns_for_preces = ['last_return', 'candle_return', 'high_low_range', 'volume_ratio_20', 'volatility_20']

predict_column = 'target_next_candle_up'

class CandleDirection(nn.Module):
    def __init__(self, input_dim:int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1), nn.Sigmoid())
    def forward(self, x):
        return self.net(x)

def spark_data_to_pd(path:str) -> pd.DataFrame:
    csv_search = glob.glob(os.path.join(path, "*.csv"))
    if not csv_search:
        csv_search = glob.glob(os.path.join(path, "part-*"))
    if not csv_search:
        raise ValueError(f'not csv in project{path}')
    df_parts = []
    for i in csv_search:
        df_part = pd.read_csv(i)
        df_parts.append(df_part)
    df = pd.concat(df_parts, ignore_index=True)
    df = df.sort_values('open_time').reset_index(drop=True)
    return df

def split_by_the_time(df: pd.DataFrame, train_ratio: float = 0.8):
    split_idx = int(len(df) * train_ratio)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    return train_df, test_df

def dataframe_to_tensors(train_df: pd.DataFrame, test_df: pd.DataFrame):
    scaler = StandardScaler()

    X_train = train_df[columns_for_preces].values
    Y_train = train_df[predict_column].values

    X_test = test_df[columns_for_preces].values
    Y_test = test_df[predict_column].values

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)

    Y_train_tensor = torch.tensor(Y_train, dtype=torch.float32).view(-1, 1)

    X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
    Y_test_tensor = torch.tensor(Y_test, dtype=torch.float32).view(-1, 1)

    return X_train_tensor, Y_train_tensor, X_test_tensor, Y_test_tensor, scaler

def training_func(model, train_data, loss_func, optimizer, times_to_proc = 20):
    model.train()
    for times_to_procs in range(1, times_to_proc+1):
        total_loss = 0.0
        for X_batch, Y_batch in train_data:
            optimizer.zero_grad()
            probabilities = model(X_batch)
            loss = loss_func(probabilities, Y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_data)
        print(f"Cycle {times_to_procs}/{times_to_proc} | loss={avg_loss:.6f}")
def evaluate_model(model, X_test_tensor, Y_test_tensor):
    model.eval()

    with torch.no_grad():
        probabilities = model(X_test_tensor)
        predictions = (probabilities >= 0.5).int()

    Y_true = Y_test_tensor.cpu().numpy().astype(int).ravel()
    Y_pred = predictions.cpu().numpy().astype(int).ravel()

    print("Y_true shape:", Y_true.shape)
    print("Y_pred shape:", Y_pred.shape)

    accuracy = accuracy_score(Y_true, Y_pred)
    precision = precision_score(Y_true, Y_pred, zero_division=0)
    recall = recall_score(Y_true, Y_pred, zero_division=0)

    print("\nEvaluation:")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")

    print("\nClassification report:")
    print(classification_report(Y_true, Y_pred, zero_division=0))

def save_artifacts(model, scaler):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": len(columns_for_preces),
            "feature_columns": columns_for_preces,
            "target_column": predict_column,
        },
        torch_set,
    )
    joblib.dump(scaler, scaller_set)

    print(f"\nSaved model to {torch_set}")
    print(f"Saved scaler to {scaller_set}")

def main():

    df = spark_data_to_pd(dataset)

    print("Loaded rows:", len(df))
    print("Columns:", df.columns.tolist())

    df = df.dropna(subset=columns_for_preces + [predict_column])

    print("Rows after dropna:", len(df))
    print("\nTarget balance:")
    print(df[predict_column].value_counts())

    train_df, test_df = split_by_the_time(df, train_ratio=0.8)

    print("\nTrain rows:", len(train_df))
    print("Test rows:", len(test_df))

    X_train_tensor, Y_train_tensor, X_test_tensor, Y_test_tensor, scaler = dataframe_to_tensors(train_df=train_df, test_df=test_df)

    train_dataset = TensorDataset(X_train_tensor, Y_train_tensor)

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=False)

    model = CandleDirection(input_dim=len(columns_for_preces))

    loss_fn = nn.BCELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
        weight_decay=1e-4,
    )

    training_func(model=model, train_data=train_loader, loss_func=loss_fn, optimizer=optimizer, times_to_proc=20)

    evaluate_model(model=model, X_test_tensor=X_test_tensor, Y_test_tensor=Y_test_tensor)
    save_artifacts(model, scaler)

if __name__ == "__main__":
    main()