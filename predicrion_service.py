import os

import joblib
import torch
from torch import nn
from dotenv import load_dotenv

from mexc_api import MexcTaken
from MistralProcessing import precessing_by_mistral


load_dotenv()


MODEL_FILE = "model_sol_5m.pt"
SCALER_FILE = "scaler_sol_5m.pkl"

MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")


class CandleDirection(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


def normalize_candles(raw):
    candles = []

    for row in raw:
        candles.append({
            "open_time": int(row[0]),
            "open": float(row[1]),
            "high": float(row[2]),
            "low": float(row[3]),
            "close": float(row[4]),
            "volume": float(row[5]),
            "close_time": int(row[6]),
        })

    candles.sort(key=lambda x: x["open_time"])

    return candles


def build_latest_data(candles, window: int = 20):
    if len(candles) < window:
        raise ValueError(f"Not enough candles. Need {window}, got {len(candles)}")

    current = candles[-1]
    previous = candles[-2]

    last_return = (current["close"] - previous["close"]) / previous["close"]
    candle_return = (current["close"] - current["open"]) / current["open"]
    high_low_range = (current["high"] - current["low"]) / current["close"]

    history = candles[-window:]

    volumes = []
    closes = []

    for candle in history:
        volumes.append(candle["volume"])
        closes.append(candle["close"])

    avg_volume_20 = sum(volumes) / len(volumes)

    volume_ratio_20 = (
        current["volume"] / avg_volume_20
        if avg_volume_20 != 0
        else 0.0
    )

    returns = []

    for i in range(1, len(closes)):
        ret = (closes[i] - closes[i - 1]) / closes[i - 1]
        returns.append(ret)

    avg_return = sum(returns) / len(returns)

    variance = sum(
        (r - avg_return) ** 2
        for r in returns
    ) / len(returns)

    volatility_20 = variance ** 0.5

    return {
        "open_time": current["open_time"],
        "last_close": current["close"],
        "last_return": last_return,
        "candle_return": candle_return,
        "high_low_range": high_low_range,
        "volume_ratio_20": volume_ratio_20,
        "volatility_20": volatility_20,
    }


def load_model_and_scaler():
    checkpoint = torch.load(MODEL_FILE, map_location="cpu")

    feature_columns = checkpoint["feature_columns"]
    input_dim = checkpoint["input_dim"]

    model = CandleDirection(input_dim=input_dim)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    scaler = joblib.load(SCALER_FILE)

    return model, scaler, feature_columns


def predict_probability(model, scaler, feature_columns, features: dict):
    X = [[features[col] for col in feature_columns]]

    X_scaled = scaler.transform(X)

    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)

    with torch.no_grad():
        prob_up = model(X_tensor).item()

    pred_class = 1 if prob_up >= 0.5 else 0

    return prob_up, pred_class


def build_mistral_payload(
    symbol: str,
    interval: str,
    features: dict,
    prob_up: float,
    pred_class: int,
):
    return {
        "symbol": symbol,
        "interval": interval,
        "market_features": features,
        "ml_prediction": {
            "prob_up": prob_up,
            "pred_class": pred_class,
            "target": "next 5m candle closes above its open",
            "model_version": "baseline_mlp_v1",
        },
        "note": "No news data is included yet.",
    }


def get_prediction(symbol: str = "SOLUSDT", interval: str = "5m") -> dict:
    if not MISTRAL_API_KEY:
        raise ValueError("MISTRAL_API_KEY is not set in .env")

    client = MexcTaken(
        symbol=symbol,
        interval=interval,
        limit=100,
    )

    raw_klines = client.take_a_klines()

    candles = normalize_candles(raw_klines)

    features = build_latest_data(candles, window=20)

    model, scaler, feature_columns = load_model_and_scaler()

    prob_up, pred_class = predict_probability(
        model=model,
        scaler=scaler,
        feature_columns=feature_columns,
        features=features,
    )

    mistral_payload = build_mistral_payload(
        symbol=symbol,
        interval=interval,
        features=features,
        prob_up=prob_up,
        pred_class=pred_class,
    )

    mistral_response = precessing_by_mistral(
        apikey=MISTRAL_API_KEY,
        Data_Mexc=mistral_payload,
    )

    return {
        "symbol": symbol,
        "interval": interval,
        "features": features,
        "ml_prediction": {
            "prob_up": prob_up,
            "pred_class": pred_class,
        },
        "mistral_payload": mistral_payload,
        "mistral_response": mistral_response,
    }