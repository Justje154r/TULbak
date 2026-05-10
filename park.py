import pyarrow.parquet as pq
import pyarrow as pa
import glob
import os

folder = "parquet_parts"
files = sorted(glob.glob(os.path.join(folder, "part_*.parquet")))

output_file = "flights_clean.parquet"

print("Найдено файлов:", len(files))

# Инициализуем writer после чтения схемы 1-го файла
first_table = pq.read_table(files[0])
writer = pq.ParquetWriter(output_file, first_table.schema)

# Записываем первый файл
writer.write_table(first_table)
print("Добавлен:", files[0])

# Потоково обрабатываем остальные файлы
for f in files[1:]:
    try:
        print("Добавляю:", f)
        table = pq.read_table(f)
        writer.write_table(table)
    except Exception as e:
        print(f"⚠️ Пропущен {f} (ошибка: {e})")

writer.close()
print("✔ Готово! Собранный Parquet находится в flights_clean.parquet")

# Мини-просмотр итогового файла
df_head = pq.read_table(output_file, columns=None).to_pandas().head()
print("\n=== Первые строки ===")
print(df_head)
