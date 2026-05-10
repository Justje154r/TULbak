"""
Скрипт для добавления погодных данных к датасету авиаперелётов.
Версия 3: добавляет погоду для ОБОИХ аэропортов (origin и dest).

Использует Open-Meteo Historical API (бесплатно, без регистрации).
"""

import pandas as pd
import requests
import glob
import os
from datetime import datetime
from time import sleep
import warnings
import re
warnings.filterwarnings('ignore')


# =============================================
# КОНФИГУРАЦИЯ
# =============================================

AIRPORTS_FILE = "air.txt"
PARQUET_INPUT_DIR = "parquet_parts"
PARQUET_OUTPUT_DIR = "parquet_weather_v2"  # Новая папка!
WEATHER_CACHE_FILE = "weather_cache_v2.parquet"  # Новый кэш!

API_DELAY = 3.0
MAX_RETRIES = 5


# =============================================
# РУЧНОЙ МАППИНГ ГОРОДОВ
# =============================================

MANUAL_CITY_COORDS = {
    "RALEIGH": (35.8801, -78.7880, "RDU"),
    "CHARLOTTESVILLE": (38.1386, -78.4526, "CHO"),
    "ROANOKE": (37.3255, -79.9754, "ROA"),
    "GREER": (34.8957, -82.2189, "GSP"),
    "MISSION": (26.1758, -98.2381, "MFE"),
    "SAN JUAN": (18.4394, -66.0018, "SJU"),
    "CHARLOTTE AMALIE": (18.3373, -64.9734, "STT"),
    "CHRISTIANSTED": (17.7019, -64.7986, "STX"),
    "MONTROSE": (38.5098, -107.8942, "MTJ"),
    "AGUADILLA": (18.4995, -67.1294, "BQN"),
    "PONCE": (18.0087, -66.5630, "PSE"),
    "PAGO PAGO": (-14.3310, -170.7105, "PPG"),
    "HILTON HEAD": (32.2244, -80.6975, "HHH"),
    "MANCHESTER": (42.9326, -71.4357, "MHT"),
    "ST. GEORGE": (37.0363, -113.5103, "SGU"),
    "SUN VALLEY": (43.5044, -114.2965, "SUN"),
    "SAULT STE. MARIE": (46.4797, -84.3594, "CIU"),
    "ARCATA": (40.9781, -124.1086, "ACV"),
    "RIVERTON": (43.0642, -108.4597, "RIW"),
    "STATE COLLEGE": (40.8493, -77.8489, "SCE"),
    "GUAM": (13.4834, 144.7959, "GUM"),
    "SAIPAN": (15.1190, 145.7295, "SPN"),
    "MOSINEE": (44.7776, -89.6668, "CWA"),
    "ASHLAND": (38.5465, -82.7381, "HTS"),
    "ST. CLOUD": (45.5465, -94.0593, "STC"),
    "INTERNATIONAL FALLS": (48.5662, -93.4031, "INL"),
}


# =============================================
# ФУНКЦИИ
# =============================================

def normalize_city(city_name):
    """Нормализует название города."""
    if pd.isna(city_name):
        return ""
    city = str(city_name).split(',')[0].strip().upper()
    city = re.sub(r'\s*(INTERNATIONAL|REGIONAL|MUNICIPAL|AIRPORT|METRO|AREA).*', '', city)
    city = re.sub(r'\s*\(.*\)', '', city)
    city = re.sub(r'\s*/.*', '', city)
    return city.strip()


def load_airports_with_cities(filepath):
    """Загружает аэропорты США."""
    columns = [
        'id', 'name', 'city', 'country', 'iata', 'icao',
        'latitude', 'longitude', 'altitude', 'timezone_offset',
        'dst', 'timezone', 'type', 'source'
    ]
    
    df = pd.read_csv(filepath, names=columns, na_values=['\\N', ''])
    df = df.dropna(subset=['city', 'latitude', 'longitude'])
    df_usa = df[df['country'] == 'United States'].copy()
    df_usa['city_norm'] = df_usa['city'].apply(normalize_city)
    
    print(f"✓ Загружено аэропортов США: {len(df_usa)}")
    return df_usa


def build_airport_mapping(parquet_files, airports_df):
    """
    Создаёт маппинг для ОБОИХ: origin и dest.
    Возвращает словарь: airport_id → (lat, lon, iata)
    """
    all_pairs = []
    
    for f in parquet_files[:10]:
        df = pd.read_parquet(f, columns=['origin', 'origin_city_name', 'dest', 'dest_city_name'])
        
        # Origin
        origin_pairs = df[['origin', 'origin_city_name']].drop_duplicates()
        origin_pairs.columns = ['airport_id', 'city_name']
        
        # Dest
        dest_pairs = df[['dest', 'dest_city_name']].drop_duplicates()
        dest_pairs.columns = ['airport_id', 'city_name']
        
        all_pairs.append(origin_pairs)
        all_pairs.append(dest_pairs)
    
    unique_pairs = pd.concat(all_pairs).drop_duplicates()
    unique_pairs['city_norm'] = unique_pairs['city_name'].apply(normalize_city)
    
    print(f"✓ Уникальных аэропортов (origin + dest): {len(unique_pairs)}")
    
    # Словарь город → координаты
    city_to_coords = {}
    for _, row in airports_df.iterrows():
        city = row['city_norm']
        if city and city not in city_to_coords:
            city_to_coords[city] = (row['latitude'], row['longitude'], row.get('iata', ''))
    
    # Добавляем ручной маппинг
    for city, coords in MANUAL_CITY_COORDS.items():
        city_to_coords[city] = coords
    
    # Матчим
    mapping = {}
    matched = 0
    unmatched = []
    
    for _, row in unique_pairs.iterrows():
        airport_id = row['airport_id']
        city_norm = row['city_norm']
        
        if city_norm in city_to_coords:
            lat, lon, iata = city_to_coords[city_norm]
            mapping[airport_id] = (lat, lon, iata)
            matched += 1
        else:
            unmatched.append((airport_id, row['city_name'], city_norm))
    
    print(f"✓ Сматчено: {matched}, не найдено: {len(unmatched)}")
    
    if unmatched and len(unmatched) <= 10:
        print(f"  Не найдены: {[u[1] for u in unmatched]}")
    
    return mapping


def fetch_weather_for_location(location_id, lat, lon, start_date, end_date):
    """Загружает погоду для одной локации."""
    url = "https://archive-api.open-meteo.com/v1/archive"
    
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date.strftime("%Y-%m-%d"),
        "end_date": end_date.strftime("%Y-%m-%d"),
        "hourly": "temperature_2m,precipitation,wind_speed_10m,surface_pressure,cloud_cover",
        "timezone": "UTC"
    }
    
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.get(url, params=params, timeout=30)
            
            if resp.status_code == 429:
                wait_time = 180 * (attempt + 1)
                print(f"⚠ Rate limit, жду {wait_time//60} мин...", end=" ", flush=True)
                sleep(wait_time)
                continue
            
            if resp.status_code != 200:
                sleep(10)
                continue
                
            data = resp.json()
            
            if "hourly" not in data:
                return None
            
            hourly = data["hourly"]
            
            df = pd.DataFrame({
                "datetime": pd.to_datetime(hourly["time"]),
                "temp": hourly.get("temperature_2m"),
                "prcp": hourly.get("precipitation"),
                "wspd": hourly.get("wind_speed_10m"),
                "pres": hourly.get("surface_pressure"),
                "cloud_cover": hourly.get("cloud_cover")
            })
            
            df["airport_id"] = location_id
            return df
            
        except Exception as e:
            print(f"  ⚠ Попытка {attempt+1}: {e}")
            sleep(30 * (attempt + 1))
    
    return None


def download_all_weather(airport_mapping, start_date, end_date, cache_file=None):
    """Загружает погоду для всех аэропортов с поддержкой дозагрузки."""
    
    existing_airports = set()
    existing_weather = None
    
    if cache_file and os.path.exists(cache_file):
        print(f"✓ Найден кэш: {cache_file}")
        existing_weather = pd.read_parquet(cache_file)
        existing_airports = set(existing_weather["airport_id"].unique())
        print(f"  В кэше: {len(existing_airports)} аэропортов")
    
    to_fetch = {k: v for k, v in airport_mapping.items() if k not in existing_airports}
    
    if not to_fetch:
        print("✓ Все аэропорты уже в кэше!")
        return existing_weather
    
    print(f"✓ Нужно загрузить: {len(to_fetch)} аэропортов")
    print(f"  Период: {start_date.date()} — {end_date.date()}")
    
    all_weather = []
    
    for i, (airport_id, (lat, lon, iata)) in enumerate(to_fetch.items(), 1):
        label = iata if iata else f"ID={airport_id}"
        print(f"  [{i}/{len(to_fetch)}] {label}...", end=" ", flush=True)
        
        df = fetch_weather_for_location(airport_id, lat, lon, start_date, end_date)
        
        if df is not None and not df.empty:
            all_weather.append(df)
            print(f"✓ {len(df)} записей")
        else:
            print("✗")
        
        sleep(API_DELAY)
        
        # Промежуточное сохранение каждые 50 аэропортов
        if i % 50 == 0 and all_weather:
            print(f"  💾 Промежуточное сохранение...")
            temp_df = pd.concat(all_weather, ignore_index=True)
            if existing_weather is not None:
                temp_df = pd.concat([existing_weather, temp_df], ignore_index=True)
            temp_df.to_parquet(cache_file, index=False)
    
    # Финальное объединение
    if all_weather:
        new_weather = pd.concat(all_weather, ignore_index=True)
        if existing_weather is not None:
            weather_df = pd.concat([existing_weather, new_weather], ignore_index=True)
        else:
            weather_df = new_weather
    else:
        weather_df = existing_weather if existing_weather is not None else pd.DataFrame()
    
    if cache_file and not weather_df.empty:
        weather_df.to_parquet(cache_file, index=False)
        print(f"✓ Кэш сохранён: {cache_file}")
    
    return weather_df


def parse_departure_time(row):
    """Создаёт datetime вылета."""
    try:
        t = int(row["crs_dep_time"])
        hour = min(t // 100, 23)
        minute = min(t % 100, 59)
        d = pd.to_datetime(row["fl_date"])
        return pd.Timestamp(d.year, d.month, d.day, hour, minute)
    except:
        return pd.NaT


def parse_arrival_time(row):
    """Создаёт datetime прилёта."""
    try:
        t = int(row["crs_arr_time"])
        hour = min(t // 100, 23)
        minute = min(t % 100, 59)
        d = pd.to_datetime(row["fl_date"])
        
        # Если время прилёта меньше времени вылета — значит следующий день
        dep_t = int(row["crs_dep_time"])
        if t < dep_t:
            d = d + pd.Timedelta(days=1)
        
        return pd.Timestamp(d.year, d.month, d.day, hour, minute)
    except:
        return pd.NaT


def merge_weather(flights_df, weather_df):
    """
    Добавляет погоду для ORIGIN и DEST аэропортов.
    """
    weather_cols = ["temp", "prcp", "wspd", "pres", "cloud_cover"]
    
    if weather_df.empty:
        for prefix in ["origin_", "dest_"]:
            for col in weather_cols:
                flights_df[f"{prefix}{col}"] = None
        return flights_df
    
    # Конвертируем типы
    flights_df["origin"] = pd.to_numeric(flights_df["origin"], errors="coerce")
    flights_df["dest"] = pd.to_numeric(flights_df["dest"], errors="coerce")
    weather_df["airport_id"] = pd.to_numeric(weather_df["airport_id"], errors="coerce")
    
    # Время вылета и прилёта
    flights_df["dep_hour"] = flights_df.apply(parse_departure_time, axis=1).dt.floor("H")
    flights_df["arr_hour"] = flights_df.apply(parse_arrival_time, axis=1).dt.floor("H")
    
    # Подготовка погоды
    weather_df["hour"] = pd.to_datetime(weather_df["datetime"]).dt.floor("H")
    
    # --- ORIGIN погода ---
    weather_origin = weather_df.rename(columns={
        "airport_id": "origin",
        "hour": "dep_hour",
        **{col: f"origin_{col}" for col in weather_cols}
    })
    
    flights_df = flights_df.merge(
        weather_origin[["origin", "dep_hour"] + [f"origin_{c}" for c in weather_cols]],
        on=["origin", "dep_hour"],
        how="left"
    )
    
    # --- DEST погода ---
    weather_dest = weather_df.rename(columns={
        "airport_id": "dest",
        "hour": "arr_hour",
        **{col: f"dest_{col}" for col in weather_cols}
    })
    
    flights_df = flights_df.merge(
        weather_dest[["dest", "arr_hour"] + [f"dest_{c}" for c in weather_cols]],
        on=["dest", "arr_hour"],
        how="left"
    )
    
    # Убираем временные колонки
    flights_df = flights_df.drop(columns=["dep_hour", "arr_hour"], errors="ignore")
    
    return flights_df


# =============================================
# MAIN
# =============================================

def main():
    print("=" * 70)
    print("ДОБАВЛЕНИЕ ПОГОДЫ ДЛЯ ORIGIN И DEST (v3)")
    print("=" * 70)
    
    os.makedirs(PARQUET_OUTPUT_DIR, exist_ok=True)
    
    # 1. Загружаем справочник
    print("\n[1/6] Загрузка справочника аэропортов...")
    if not os.path.exists(AIRPORTS_FILE):
        print(f"⚠ Файл {AIRPORTS_FILE} не найден!")
        return
    airports_df = load_airports_with_cities(AIRPORTS_FILE)
    
    # 2. Находим файлы
    print("\n[2/6] Поиск parquet файлов...")
    files = sorted(glob.glob(f"{PARQUET_INPUT_DIR}/part_*.parquet"))
    files = [f for f in files if "_weather" not in f]
    
    if not files:
        print("⚠ Файлы не найдены!")
        return
    print(f"✓ Найдено файлов: {len(files)}")
    
    # 3. Создаём маппинг (origin + dest)
    print("\n[3/6] Создание маппинга аэропортов...")
    airport_mapping = build_airport_mapping(files, airports_df)
    
    if not airport_mapping:
        print("⚠ Не удалось создать маппинг!")
        return
    
    # 4. Определяем даты
    print("\n[4/6] Анализ дат...")
    min_date = None
    max_date = None
    
    for f in files:
        df = pd.read_parquet(f, columns=["fl_date"])
        dates = pd.to_datetime(df["fl_date"])
        file_min, file_max = dates.min(), dates.max()
        
        if min_date is None or file_min < min_date:
            min_date = file_min
        if max_date is None or file_max > max_date:
            max_date = file_max
    
    print(f"✓ Период: {min_date.date()} — {max_date.date()}")
    
    # 5. Загружаем погоду
    print("\n[5/6] Загрузка погоды...")
    weather_df = download_all_weather(airport_mapping, min_date, max_date, WEATHER_CACHE_FILE)
    
    if weather_df.empty:
        print("⚠ Погода не загружена!")
    else:
        print(f"✓ Записей погоды: {len(weather_df):,}")
        print(f"✓ Аэропортов в кэше: {weather_df['airport_id'].nunique()}")
    
    # 6. Обрабатываем файлы
    print("\n[6/6] Обработка файлов...")
    print("-" * 70)
    
    total_rows = 0
    total_origin_weather = 0
    total_dest_weather = 0
    
    for i, f in enumerate(files, 1):
        basename = os.path.basename(f)
        print(f"[{i}/{len(files)}] {basename}...", end=" ", flush=True)
        
        df = pd.read_parquet(f)
        rows = len(df)
        total_rows += rows
        
        df = merge_weather(df, weather_df)
        
        origin_filled = df["origin_temp"].notna().sum()
        dest_filled = df["dest_temp"].notna().sum()
        total_origin_weather += origin_filled
        total_dest_weather += dest_filled
        
        origin_pct = origin_filled / rows * 100 if rows > 0 else 0
        dest_pct = dest_filled / rows * 100 if rows > 0 else 0
        
        out = os.path.join(PARQUET_OUTPUT_DIR, basename.replace(".parquet", "_weather.parquet"))
        df.to_parquet(out, index=False)
        
        print(f"✓ origin: {origin_pct:.0f}%, dest: {dest_pct:.0f}%")
    
    # Итог
    print("\n" + "=" * 70)
    print("ГОТОВО!")
    print("=" * 70)
    
    origin_pct = total_origin_weather / total_rows * 100 if total_rows > 0 else 0
    dest_pct = total_dest_weather / total_rows * 100 if total_rows > 0 else 0
    
    print(f"""
Статистика:
  • Обработано строк: {total_rows:,}
  • С погодой origin: {total_origin_weather:,} ({origin_pct:.1f}%)
  • С погодой dest:   {total_dest_weather:,} ({dest_pct:.1f}%)

Файлы:
  • Результаты: {PARQUET_OUTPUT_DIR}/
  • Кэш погоды: {WEATHER_CACHE_FILE}

Добавленные признаки:
  Origin (вылет):
    • origin_temp, origin_prcp, origin_wspd, origin_pres, origin_cloud_cover
  
  Dest (прилёт):
    • dest_temp, dest_prcp, dest_wspd, dest_pres, dest_cloud_cover
""")


if __name__ == "__main__":
    main()