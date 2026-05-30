from pyspark.sql import SparkSession, Window
from pyspark.sql.functions import col, lag, lead, avg, stddev

def create_spark_session(app_name: str = 'dataset_builder'):
    spark = (
        SparkSession.builder.master('local[*]').appName(app_name).config("spark.sql.session.timeZone", "UTC").getOrCreate()
    )
    spark.sparkContext.setLogLevel('ERROR')
    return spark

def create_datasetic(spark: SparkSession, candles: list[dict]):
    df = spark.createDataFrame(candles)

    window_by_time = Window.orderBy('open_time')
    rolling_20 = window_by_time.rowsBetween(-19, 0)

    df = df.withColumn('previous_close', lag('close', 1).over(window_by_time))

    df = df.withColumn("next_open", lead("open", 1).over(window_by_time))

    df = df.withColumn("next_close", lead("close", 1).over(window_by_time))

    df = df.withColumn("last_return", (col("close") - col("previous_close")) / col("previous_close"))

    df = df.withColumn("candle_return", (col("close") - col("open")) / col("open"))

    df = df.withColumn("high_low_range", (col("high") - col("low")) / col("close"))

    df = df.withColumn("avg_volume_20", avg("volume").over(rolling_20))

    df = df.withColumn("volume_ratio_20", col("volume") / col("avg_volume_20"))

    df = df.withColumn("volatility_20", stddev("last_return").over(rolling_20))

    df = df.withColumn("target_next_candle_up", (col("next_close") > col("next_open")).cast("int"))

    dataset = df.select(
        "open_time",
        "last_return",
        "candle_return",
        "high_low_range",
        "volume_ratio_20",
        "volatility_20",
        "target_next_candle_up",
    )
    dataset = dataset.dropna()
    return dataset

def save_spark_dataset(dataset, path: str = "dataset_sol_5m_spark"):
    dataset.write.mode("overwrite").option("header", True).csv(path)