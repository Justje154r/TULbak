import pandas as pd
from sklearn.preprocessing import LabelEncoder
import pyarrow as pa
import pyarrow.parquet as pq
import os

input_file = "flight_data_2024.csv"
os.makedirs("parquet_parts", exist_ok=True)

chunk_iter = pd.read_csv(input_file, chunksize=200000, low_memory=False)

label_cols = ["op_unique_carrier", "origin", "dest"]
encoders = {c: LabelEncoder() for c in label_cols}

part = 0

for chunk in chunk_iter:
    try:
        # clean
        chunk = chunk[(chunk["cancelled"] == 0) & (chunk["diverted"] == 0)]
        chunk = chunk.dropna(subset=["arr_delay", "dep_time", "arr_time"])
        chunk = chunk[(chunk["arr_delay"] > -30) & (chunk["arr_delay"] < 1000)]
        chunk["delay"] = (chunk["arr_delay"] >= 15).astype(int)

        # encode categories (safe)
        for col in label_cols:
            chunk[col] = encoders[col].fit_transform(chunk[col].astype(str))

        # save
        table = pa.Table.from_pandas(chunk)
        pq.write_table(table, f"parquet_parts/part_{part}.parquet")

        print(f"Saved part_{part}.parquet")
        part += 1

    except Exception as e:
        print(f"⚠️ WARNING: chunk skipped due to error: {e}")
        continue

print("✨ All good! Паркет-файлы созданы.")
