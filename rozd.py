import pyarrow.parquet as pq
import pyarrow as pa
import os
import glob
import numpy as np

# Папки
os.makedirs("split/train", exist_ok=True)
os.makedirs("split/val", exist_ok=True)
os.makedirs("split/test", exist_ok=True)

files = sorted(glob.glob("parquet_parts/part_*.parquet"))
print("Файлов:", len(files))

train_ratio = 0.90
val_ratio   = 0.05
test_ratio  = 0.05

part = 0

for f in files:
    print("Обрабатываю:", f)

    # читаем таблицу (200k строк, ок)
    table = pq.read_table(f)

    n = table.num_rows

    # перемешиваем индексы внутри каждого чанка
    idx = np.random.permutation(n)

    train_end = int(n * train_ratio)
    val_end   = train_end + int(n * val_ratio)

    train_idx = idx[:train_end]
    val_idx   = idx[train_end:val_end]
    test_idx  = idx[val_end:]

    train_table = table.take(pa.array(train_idx))
    val_table   = table.take(pa.array(val_idx))
    test_table  = table.take(pa.array(test_idx))

    # сохраняем
    pq.write_table(train_table, f"split/train/part_{part}.parquet")
    pq.write_table(val_table,   f"split/val/part_{part}.parquet")
    pq.write_table(test_table,  f"split/test/part_{part}.parquet")

    print(f" → train: {train_table.num_rows}, val: {val_table.num_rows}, test: {test_table.num_rows}")
    part += 1

print("Готово! Все данные распределены по split/train, split/val, split/test")
