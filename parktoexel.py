import pandas as pd

# Укажи путь к одному weather-parquet
in_file = "parquet_weather/part_0_weather.parquet"
out_file = "part_0_weather.xlsx"

df = pd.read_parquet(in_file)

# Можно ограничить количество строк, если слишком большой:
# df = df.head(50000)

df.to_excel(out_file, index=False)

print("✔ Hotovo! Soubor uložen jako:", out_file)
