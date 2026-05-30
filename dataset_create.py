import csv
from ml_dataset import create_spark_session, create_datasetic, save_spark_dataset

def load_from_csv_candles(path: str='raw_klines_sol_5m.csv'):
    candles = []
    with open(path, "r", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            candles.append({
                "open_time": int(row["open_time"]),
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row["volume"]),
                "close_time": int(row["close_time"]),
            })
    candles.sort(key=lambda x:x['open_time'])
    return candles

def main():
    candles = load_from_csv_candles('raw_klines_sol_5m.csv')
    print(len(candles))
    spark = create_spark_session("build_sol_dataset_from_raw")
    dataset = create_datasetic(spark, candles)
    dataset.show()
    dataset.printSchema()
    dataset.groupBy("target_next_candle_up").count().show()
    save_spark_dataset(dataset, "dataset_sol_5m_spark")
    print("Saved Spark dataset to dataset_sol_5m_spark")
    spark.stop()
if __name__ == '__main__':
    main()