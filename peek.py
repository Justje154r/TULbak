import pyarrow.dataset as ds
import pyarrow as pa

# Имя твоего большого parquet
file_path = "flights_clean.parquet"

# Загружаем как датасет (НЕ в память!)
dataset = ds.dataset(file_path, format="parquet")

# Настраиваем сканирование
scanner = dataset.scanner(batch_size=5000)  # маленькие батчи

count = 0
for batch in scanner.to_batches():
    table = pa.Table.from_batches([batch])
    print(table.to_pandas().head())   # показываем первые строки
    break