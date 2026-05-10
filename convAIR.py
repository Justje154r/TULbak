import pandas as pd

# Читаем исходный файл как CSV
df = pd.read_csv(
    "air.txt",
    header=None,
    quotechar='"',
    delimiter=","
)

# Присваиваем правильные названия колонок
df.columns = [
    "id",
    "airport_name",
    "city",
    "country",
    "iata",
    "icao",
    "latitude",
    "longitude",
    "altitude",
    "timezone",
    "dst",
    "tz_db",
    "type",
    "source"
]

# Оставляем только нужные колонки
df = df[["iata", "icao", "latitude", "longitude", "city", "country"]]

# Убираем строки без IATA-кода (нам нужны только аэропорты с 3-буквенным кодом)
df = df.dropna(subset=["iata"])
df = df[df["iata"].str.len() == 3]

# Сохраняем в Excel
df.to_excel("air.xlsx", index=False)

print("Готово! Файл air.xlsx создан.")
