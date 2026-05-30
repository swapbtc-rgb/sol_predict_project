import csv
import time
from datetime import datetime, timezone
import requests

from mexc_api import MexcTaken

five_min_ms = 60*1000*5

def all_time_to_ms(dt:datetime):
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def candles_normolizer(canddle):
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

def candles_to_csv(candles, path:str='raw_klines_sol_5m.csv'):
    if not candles:
        raise ValueError('Candles are empty')
    keys = candles[0].keys()
    with open(path, 'w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(candles)

def cand_info_vacuum(symbol: str = 'SOLUSDT', frame: str = '5m', start_dt: datetime = datetime(2025, 1, 1, tzinfo=timezone.utc), end_dt: datetime | None = None, candles_max_amount = 500):

    if end_dt is None:
        end_dt = datetime.now(timezone.utc)
    start_ms = all_time_to_ms(start_dt)
    end_ms = all_time_to_ms(end_dt)

    client = MexcTaken(symbol=symbol, limit=candles_max_amount, interval=frame)

    great_candle_mass = []
    while start_ms < end_ms:
        try:
            batch_end_ms = min(
                start_ms + candles_max_amount * five_min_ms,
                end_ms
            )
            ask = client.take_a_klines(
                start_time=start_ms,
                end_time=batch_end_ms,
            )
        except requests.exceptions.ReadTimeout:
            print("Read timeout. Sleeping and retrying...")
            time.sleep(3)
            continue
        except requests.exceptions.RequestException as e:
            print(f"Request failed: {e}. Sleeping and retrying...")
            time.sleep(5)
            continue
        if not ask:
            print('No more data returned')
            start_ms = batch_end_ms + five_min_ms
            continue
        great_candle_mass.extend(ask)
        last_open_time = int(ask[-1][0])
        start_ms = last_open_time + five_min_ms
        print(
            f"Fetched batch={len(ask)} | "
            f"total={len(great_candle_mass)} | "
            f"last_open_time={last_open_time}"
        )

        time.sleep(0.5)
    new_achived = candles_normolizer(great_candle_mass)
    unique = {}
    for candles in new_achived:
        unique[candles['open_time']] = candles
    new_achived = list(unique.values())
    new_achived.sort(key=lambda x : x['open_time'])

    return new_achived

if __name__== '__main__':
    candles = cand_info_vacuum(symbol='SOLUSDT', frame='5m', start_dt=datetime(2026, 1, 1, tzinfo=timezone.utc), candles_max_amount=500)
    print('total norm candles', len(candles))
    candles_to_csv(candles, path='raw_klines_sol_5m.csv')
    print('saved')
