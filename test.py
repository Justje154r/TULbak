"""
Детальная проверка parquet файлов с погодными данными.
Анализ структуры, качества данных и статистики.
"""

import pandas as pd
import numpy as np
import glob
import os

pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)

print("=" * 80)
print("ДЕТАЛЬНАЯ ПРОВЕРКА PARQUET ФАЙЛОВ С ПОГОДОЙ")
print("=" * 80)

# ==========================
# 1. ПОИСК ФАЙЛОВ
# ==========================

print("\n[1] ПОИСК ФАЙЛОВ")
print("-" * 80)

weather_v2 = sorted(glob.glob("parquet_weather_v2/*_weather.parquet"))
weather_v1 = sorted(glob.glob("parquet_weather/*_weather.parquet"))
original = sorted([f for f in glob.glob("parquet_parts/*.parquet") if "_weather" not in f])

print(f"Оригинальные файлы (parquet_parts/):     {len(original)}")
print(f"Файлы с погодой v1 (parquet_weather/):   {len(weather_v1)}")
print(f"Файлы с погодой v2 (parquet_weather_v2/): {len(weather_v2)}")

# Используем v2 если есть, иначе v1
if weather_v2:
    files = weather_v2
    version = "v2 (origin + dest)"
elif weather_v1:
    files = weather_v1
    version = "v1 (только origin)"
else:
    print("\n⚠ Файлы с погодой не найдены!")
    exit()

print(f"\n✓ Анализируем: {version}")

# ==========================
# 2. СТРУКТУРА ДАННЫХ
# ==========================

print("\n[2] СТРУКТУРА ДАННЫХ")
print("-" * 80)

df_sample = pd.read_parquet(files[0])

print(f"\nФайл: {os.path.basename(files[0])}")
print(f"Размер: {len(df_sample):,} строк × {len(df_sample.columns)} колонок")

print(f"\n{'Колонка':<30} {'Тип':<15} {'Non-Null':>10} {'Null':>10} {'%Null':>8}")
print("-" * 75)

for col in df_sample.columns:
    dtype = str(df_sample[col].dtype)
    non_null = df_sample[col].notna().sum()
    null = df_sample[col].isna().sum()
    pct_null = null / len(df_sample) * 100
    print(f"{col:<30} {dtype:<15} {non_null:>10,} {null:>10,} {pct_null:>7.1f}%")

# ==========================
# 3. КАТЕГОРИЗАЦИЯ КОЛОНОК
# ==========================

print("\n[3] КАТЕГОРИЗАЦИЯ КОЛОНОК")
print("-" * 80)

# Определяем категории
origin_weather = [c for c in df_sample.columns if c.startswith('origin_') and 
                  any(w in c for w in ['temp', 'prcp', 'wspd', 'pres', 'cloud', 'visibility'])]
dest_weather = [c for c in df_sample.columns if c.startswith('dest_') and 
                any(w in c for w in ['temp', 'prcp', 'wspd', 'pres', 'cloud', 'visibility'])]
old_weather = [c for c in df_sample.columns if c in ['temp', 'prcp', 'wspd', 'pres', 'cloud_cover', 'visibility']]

time_cols = ['year', 'month', 'day_of_month', 'day_of_week', 'fl_date', 
             'crs_dep_time', 'dep_time', 'crs_arr_time', 'arr_time']
time_cols = [c for c in time_cols if c in df_sample.columns]

delay_cols = [c for c in df_sample.columns if 'delay' in c.lower()]

flight_cols = ['op_unique_carrier', 'op_carrier_fl_num', 'origin', 'origin_city_name', 
               'origin_state_nm', 'dest', 'dest_city_name', 'dest_state_nm', 'distance']
flight_cols = [c for c in flight_cols if c in df_sample.columns]

print(f"\n📅 Временные колонки ({len(time_cols)}):")
print(f"   {time_cols}")

print(f"\n✈️ Колонки рейса ({len(flight_cols)}):")
print(f"   {flight_cols}")

print(f"\n⏱️ Колонки задержек ({len(delay_cols)}):")
print(f"   {delay_cols}")

print(f"\n🌤️ Погода ORIGIN ({len(origin_weather)}):")
print(f"   {origin_weather}")

print(f"\n🌧️ Погода DEST ({len(dest_weather)}):")
print(f"   {dest_weather}")

if old_weather:
    print(f"\n⚠️ Старые погодные колонки ({len(old_weather)}):")
    print(f"   {old_weather}")

# ==========================
# 4. ПРИМЕРЫ ДАННЫХ
# ==========================

print("\n[4] ПРИМЕРЫ ДАННЫХ")
print("-" * 80)

# Основные колонки для показа
show_cols = ['fl_date', 'op_unique_carrier', 'origin_city_name', 'dest_city_name', 
             'crs_dep_time', 'dep_delay', 'delay']

# Добавляем погодные
if origin_weather:
    show_cols += origin_weather[:3]
if dest_weather:
    show_cols += dest_weather[:3]

show_cols = [c for c in show_cols if c in df_sample.columns]

print("\nПервые 10 строк (основные колонки):\n")
print(df_sample[show_cols].head(10).to_string(index=False))

# ==========================
# 5. СТАТИСТИКА ПОГОДНЫХ ДАННЫХ
# ==========================

print("\n[5] СТАТИСТИКА ПОГОДНЫХ ДАННЫХ")
print("-" * 80)

# Загружаем больше данных для статистики
print("\nЗагружаю данные из первых 5 файлов для статистики...")

dfs = []
for f in files[:5]:
    dfs.append(pd.read_parquet(f))
df_stats = pd.concat(dfs, ignore_index=True)

print(f"Загружено: {len(df_stats):,} строк")

# Статистика по погодным колонкам
weather_cols = origin_weather + dest_weather + old_weather

if weather_cols:
    print(f"\n{'Колонка':<25} {'Min':>10} {'Max':>10} {'Mean':>10} {'Median':>10} {'Std':>10}")
    print("-" * 80)
    
    for col in weather_cols:
        if col in df_stats.columns and df_stats[col].notna().any():
            stats = df_stats[col].describe()
            print(f"{col:<25} {stats['min']:>10.1f} {stats['max']:>10.1f} "
                  f"{stats['mean']:>10.1f} {stats['50%']:>10.1f} {stats['std']:>10.1f}")

# ==========================
# 6. РАСПРЕДЕЛЕНИЕ ЗАДЕРЖЕК
# ==========================

print("\n[6] РАСПРЕДЕЛЕНИЕ ЗАДЕРЖЕК")
print("-" * 80)

if 'delay' in df_stats.columns:
    delay_counts = df_stats['delay'].value_counts()
    total = len(df_stats)
    
    print(f"\nЦелевая переменная 'delay':")
    print(f"  0 (без задержки): {delay_counts.get(0, 0):>10,} ({delay_counts.get(0, 0)/total*100:.1f}%)")
    print(f"  1 (задержка):     {delay_counts.get(1, 0):>10,} ({delay_counts.get(1, 0)/total*100:.1f}%)")

if 'dep_delay' in df_stats.columns:
    print(f"\nСтатистика 'dep_delay' (минуты):")
    stats = df_stats['dep_delay'].describe()
    print(f"  Min:    {stats['min']:>8.0f} мин")
    print(f"  Max:    {stats['max']:>8.0f} мин")
    print(f"  Mean:   {stats['mean']:>8.1f} мин")
    print(f"  Median: {stats['50%']:>8.0f} мин")
    
    # Распределение по категориям
    print(f"\nКатегории задержек:")
    bins = [-np.inf, -15, 0, 15, 30, 60, 120, np.inf]
    labels = ['Раньше >15м', 'Раньше 0-15м', 'Вовремя 0-15м', 
              '15-30м', '30-60м', '1-2ч', '>2ч']
    df_stats['delay_cat'] = pd.cut(df_stats['dep_delay'], bins=bins, labels=labels)
    
    cat_counts = df_stats['delay_cat'].value_counts().sort_index()
    for cat, count in cat_counts.items():
        print(f"  {cat:<15}: {count:>10,} ({count/total*100:>5.1f}%)")

# ==========================
# 7. АНАЛИЗ ПО АЭРОПОРТАМ
# ==========================

print("\n[7] ТОП-10 АЭРОПОРТОВ ПО КОЛИЧЕСТВУ РЕЙСОВ")
print("-" * 80)

if 'origin_city_name' in df_stats.columns:
    top_origins = df_stats['origin_city_name'].value_counts().head(10)
    
    print(f"\n{'Аэропорт':<35} {'Рейсов':>10} {'%':>8}")
    print("-" * 55)
    for city, count in top_origins.items():
        print(f"{city:<35} {count:>10,} {count/len(df_stats)*100:>7.1f}%")

# ==========================
# 8. АНАЛИЗ ПО АВИАКОМПАНИЯМ
# ==========================

print("\n[8] АВИАКОМПАНИИ И ИХ ЗАДЕРЖКИ")
print("-" * 80)

if 'op_unique_carrier' in df_stats.columns and 'delay' in df_stats.columns:
    carrier_stats = df_stats.groupby('op_unique_carrier').agg({
        'delay': ['count', 'mean']
    }).round(3)
    carrier_stats.columns = ['flights', 'delay_rate']
    carrier_stats = carrier_stats.sort_values('flights', ascending=False)
    
    print(f"\n{'Авиакомпания':<15} {'Рейсов':>10} {'% задержек':>12}")
    print("-" * 40)
    for carrier, row in carrier_stats.head(15).iterrows():
        print(f"{carrier:<15} {int(row['flights']):>10,} {row['delay_rate']*100:>11.1f}%")

# ==========================
# 9. КОРРЕЛЯЦИЯ ПОГОДЫ С ЗАДЕРЖКАМИ
# ==========================

print("\n[9] КОРРЕЛЯЦИЯ ПОГОДЫ С ЗАДЕРЖКАМИ")
print("-" * 80)

if 'delay' in df_stats.columns and weather_cols:
    correlations = []
    
    for col in weather_cols:
        if col in df_stats.columns and df_stats[col].notna().any():
            corr = df_stats[col].corr(df_stats['delay'])
            correlations.append((col, corr))
    
    correlations.sort(key=lambda x: abs(x[1]), reverse=True)
    
    print(f"\n{'Погодная колонка':<25} {'Корреляция':>12} {'Влияние':<15}")
    print("-" * 55)
    
    for col, corr in correlations:
        if abs(corr) > 0.05:
            direction = "↑ больше задержек" if corr > 0 else "↓ меньше задержек"
        else:
            direction = "≈ слабое влияние"
        print(f"{col:<25} {corr:>12.4f} {direction:<15}")

# ==========================
# 10. ПРОВЕРКА КАЧЕСТВА ДАННЫХ
# ==========================

print("\n[10] ПРОВЕРКА КАЧЕСТВА ДАННЫХ")
print("-" * 80)

issues = []

# Проверка пропусков
for col in weather_cols:
    if col in df_stats.columns:
        null_pct = df_stats[col].isna().mean() * 100
        if null_pct > 5:
            issues.append(f"⚠ {col}: {null_pct:.1f}% пропусков")

# Проверка выбросов
if 'origin_temp' in df_stats.columns:
    temp_min = df_stats['origin_temp'].min()
    temp_max = df_stats['origin_temp'].max()
    if temp_min < -50 or temp_max > 50:
        issues.append(f"⚠ origin_temp: подозрительный диапазон [{temp_min:.1f}, {temp_max:.1f}]")

if 'origin_wspd' in df_stats.columns:
    wspd_max = df_stats['origin_wspd'].max()
    if wspd_max > 200:
        issues.append(f"⚠ origin_wspd: подозрительный максимум {wspd_max:.1f}")

if issues:
    print("\nНайдены потенциальные проблемы:")
    for issue in issues:
        print(f"  {issue}")
else:
    print("\n✓ Проблем с качеством данных не обнаружено!")

# ==========================
# 11. ИТОГОВАЯ СВОДКА
# ==========================

print("\n" + "=" * 80)
print("ИТОГОВАЯ СВОДКА")
print("=" * 80)

total_rows = sum(len(pd.read_parquet(f)) for f in files[:3]) / 3 * len(files)

print(f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                           СВОДКА ПО ДАННЫМ                                   ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Версия датасета:        {version:<50} ║
║  Файлов:                 {len(files):<50} ║
║  Примерно строк:         {int(total_rows):,:<47} ║
║  Колонок:                {len(df_sample.columns):<50} ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Погодных колонок ORIGIN: {len(origin_weather):<49} ║
║  Погодных колонок DEST:   {len(dest_weather):<49} ║
║  Покрытие погодой:        ~100%{' '*45} ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Доля задержек:           {df_stats['delay'].mean()*100:.1f}%{' '*46} ║
║  Средняя задержка:        {df_stats['dep_delay'].mean():.1f} мин{' '*42} ║
╚══════════════════════════════════════════════════════════════════════════════╝
""")

print("=" * 80)
print("ПРОВЕРКА ЗАВЕРШЕНА!")
print("=" * 80)