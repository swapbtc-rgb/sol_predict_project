import joblib
import torch
from torch import nn
from mexc_api import MexcTaken
from MistralProcessing import precessing_by_mistral

mistral_key = 'skHlCWadaEf3DVCx7PFJThxXqNQ4Eprw'

model_file = 'model_sol_5m.pt'
scaler_file = 'scaler_sol_5m.pkl'
#deeplearning school курс
class CandleDirection(nn.Module):
    def __init__(self, input_dim:int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1), nn.Sigmoid())
    def forward(self, x):
        return self.net(x)
def normalize_candles(raw):
    candles = []

    for row in raw:
        candles.append({
            'open_time': int(row[0]),
            "open": float(row[1]),
            "high": float(row[2]),
            "low": float(row[3]),
            "close": float(row[4]),
            "volume": float(row[5]),
            "close_time": int(row[6]),
        })
    candles.sort(key=lambda x:x['open_time'])
    return candles
def build_latest_data(mass, window=20):
    if len(mass) < window:
        raise ValueError('not enought candles')
    current = mass[-1]
    previous = mass[-2]

    previous_change_delta = (current['close'] - previous['close']) / previous['close']
    current_delta = (current['close'] - current['open']) / current['open']
    current_max_min_delta = (current['high']-current['low']) / current['close']

    preparation_20_vol_closes = mass[-window:]

    volume_20 = []
    closes_20 = []
    for i in preparation_20_vol_closes:
        volume_20.append(i['volume'])
    for i in preparation_20_vol_closes:
        closes_20.append(i['close'])
    avg_volume_20 = sum(volume_20) / len(volume_20)
    volume_ratio_20 = (
        current["volume"] / avg_volume_20
        if avg_volume_20 != 0
        else 0.0
    )
    delta_closes = []
    for i in range(1, len(closes_20)):
        apings = (closes_20[i] - closes_20[i-1]) / closes_20[i-1]
        delta_closes.append(apings)

    avg_closes_20 = float(sum(delta_closes)/len(delta_closes))
    culcer = 0
    for r in delta_closes:
        culcer += ((r - avg_closes_20)**2)/len(delta_closes)
    volatility_20 = culcer**0.5
    return {
        "open_time": current["open_time"],
        "last_close": current["close"],
        "last_return": previous_change_delta,
        "candle_return": current_delta,
        "high_low_range": current_max_min_delta,
        "volume_ratio_20": volume_ratio_20,
        "volatility_20": volatility_20,
    }

def load_model_and_scaler():

    checkpoint = torch.load(model_file, map_location="cpu")
    feature_columns = checkpoint["feature_columns"]
    input_dim = checkpoint["input_dim"]
    model = CandleDirection(input_dim=input_dim)
    model.load_state_dict(checkpoint["model_state_dict"])

    model.eval()
    scaler = joblib.load(scaler_file)

    return model, scaler, feature_columns

def predict_probability(model, scaler, feature_columns, features: dict):

    X = [[features[col] for col in feature_columns]]
    X_scaled = scaler.transform(X)
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)

    with torch.no_grad():

        prob_up = model(X_tensor).item()

    pred_class = 1 if prob_up >= 0.5 else 0
    return prob_up, pred_class

def mistral_proc(parametres:dict, forcastion:float, pred_class):
    return {
        'symbol':'SOL',
        'interval':'5m',
        'features': parametres,
        'ml_prediction':{
            'probability': forcastion,
            'class': pred_class,
            'target':'next 5 min will be closed above the previous with probability'
        }
    }

def main():
    client = MexcTaken(
        symbol="SOLUSDT",
        interval="5m",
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

    mistral_payload = mistral_proc(

        parametres=features,

        forcastion=prob_up,

        pred_class=pred_class,

    )

    mistralee = precessing_by_mistral(apikey=mistral_key, Data_Mexc=mistral_payload)

    print("\nMistral response:")

    print(mistralee)

    print("Latest features:")
    print(features)
    print("\nPrediction:")
    print(f"prob_up: {prob_up:.4f}")
    print(f"pred_class: {pred_class}")

    if pred_class == 1:
        print("Model interpretation: next candle is more likely UP")

    else:
        print("Model interpretation: next candle is more likely NOT UP")

    print("\nMistral payload:")
    print(mistral_payload)
if __name__ == "__main__":
    main()

