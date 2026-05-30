from mexc_api import MexcTaken
#from MistralProcessing import precessing_by_mistral
from ml_dataset import (
    create_spark_session,
    create_datasetic,
    save_spark_dataset,
)

#mistral_key = 'skHlCWadaEf3DVCx7PFJThxXqNQ4Eprw'

def candles(canddle):
    mass = []
    for i in canddle:
        mass.append({
            'open_time': int(i[0]),
            'open': float(i[1]),
            'high': float(i[2]),
            'low': float(i[3]),
            'close': float(i[4]),
            'volume': float(i[5]),
            'close_time': int(i[6])
        })

    return mass

def main_params(mass):
    if len(mass) < 20:
        raise ValueError(f'need at least 20 candles. now exist{len(mass)}')
    current = mass[-1]
    previous = mass[-2]

    price_delta = (current['close']-previous['close'])/previous['close']
    candle_delta = (current['close']-current['open'])/current['open']
    high_low_delta = (current['high']-current['low'])/current['close']

    twenty_volumes = []
    twenty_closes = []
    for i in mass[-20:]:
        twenty_volumes.append(i['volume'])
    for i in mass[-20:]:
        twenty_closes.append(i['close'])

    twenty_mid_vol = sum(twenty_volumes)/len(twenty_volumes)

    current_vol_to_all = current['volume'] / twenty_mid_vol

    last_changes = []
    for i in range(1, len(twenty_closes)):
        chan = (twenty_closes[i] - twenty_closes[i-1])/twenty_closes[i-1]
        last_changes.append(chan)

    mid_twenty_price_change = sum(last_changes) / len(last_changes)

    dispersion = sum(
        (r - mid_twenty_price_change) ** 2
        for r in last_changes
    ) / len(last_changes)

    volatility_twenty = dispersion ** 0.5

    output_dict = {
    "last_close": current["close"],
    "last_return": price_delta,
    "candle_return": candle_delta,
    "high_low_range": high_low_delta,
    "volume": current["volume"],
    "avg_volume_20": twenty_mid_vol,
    "volume_ratio_20": current_vol_to_all,
    "volatility_20": volatility_twenty,
    }
    return output_dict



def main():
    client = MexcTaken(symbol="SOLUSDT", interval="5m", limit=100)
    klines_raw = client.take_a_klines()
    normalized_candles = candles(klines_raw)
    spark = create_spark_session()
    spark_dataset = create_datasetic(
        spark=spark,
        candles=normalized_candles,
    )
    spark_dataset.show()
    spark_dataset.printSchema()
    save_spark_dataset(
        spark_dataset,
        path="dataset_sol_5m_spark"
    )
    spark.stop()

if __name__ == '__main__':
    main()