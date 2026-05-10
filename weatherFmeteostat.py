"""
Скрипт для добавления погодных данных к датасету авиаперелётов.
Версия 2: работает с числовыми ID аэропортов через матчинг по городам.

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

AIRPORTS_FILE = "air.txt"              # Файл с координатами аэропортов
PARQUET_INPUT_DIR = "parquet_parts"    # Папка с исходными parquet файлами  
PARQUET_OUTPUT_DIR = "parquet_weather" # Папка для результатов
WEATHER_CACHE_FILE = "weather_cache.parquet"  # Кэш погоды
AIRPORT_MAPPING_FILE = "airport_id_mapping.csv"  # Маппинг ID → координаты

API_DELAY = 3.0       # 3 секунды между запросами
MAX_RETRIES = 5       # Больше попыток


# =============================================
# 1. СОЗДАНИЕ МАППИНГА ID → КООРДИНАТЫ
# =============================================

# Ручной маппинг для городов, которые не матчатся автоматически
# Формат: "NORMALIZED_CITY": (latitude, longitude, "IATA")
MANUAL_CITY_COORDS = {
    "RALEIGH": (35.8801, -78.7880, "RDU"),           # Raleigh/Durham
    "CHARLOTTESVILLE": (38.1386, -78.4526, "CHO"),   # Charlottesville, VA
    "ROANOKE": (37.3255, -79.9754, "ROA"),           # Roanoke, VA
    "GREER": (34.8957, -82.2189, "GSP"),             # Greenville-Spartanburg
    "MISSION": (26.1758, -98.2381, "MFE"),           # McAllen, TX
    "SAN JUAN": (18.4394, -66.0018, "SJU"),          # San Juan, Puerto Rico
    "CHARLOTTE AMALIE": (18.3373, -64.9734, "STT"),  # St. Thomas, USVI
    "CHRISTIANSTED": (17.7019, -64.7986, "STX"),     # St. Croix, USVI
    "MONTROSE": (38.5098, -107.8942, "MTJ"),         # Montrose, CO
    "AGUADILLA": (18.4995, -67.1294, "BQN"),         # Aguadilla, Puerto Rico
    "PONCE": (18.0087, -66.5630, "PSE"),             # Ponce, Puerto Rico
    "PAGO PAGO": (-14.3310, -170.7105, "PPG"),       # American Samoa
    "HILTON HEAD": (32.2244, -80.6975, "HHH"),       # Hilton Head Island, SC
    "MANCHESTER": (42.9326, -71.4357, "MHT"),        # Manchester, NH
    "ST. GEORGE": (37.0363, -113.5103, "SGU"),       # St. George, UT
    "SUN VALLEY": (43.5044, -114.2965, "SUN"),       # Sun Valley/Hailey, ID
    "SAULT STE. MARIE": (46.4797, -84.3594, "CIU"), # Sault Ste. Marie, MI
    "ARCATA": (40.9781, -124.1086, "ACV"),           # Arcata/Eureka, CA
    "RIVERTON": (43.0642, -108.4597, "RIW"),         # Riverton, WY
    "STATE COLLEGE": (40.8493, -77.8489, "SCE"),     # State College, PA
    "GUAM": (13.4834, 144.7959, "GUM"),              # Guam
    "SAIPAN": (15.1190, 145.7295, "SPN"),            # Saipan
    "MOSINEE": (44.7776, -89.6668, "CWA"),           # Central Wisconsin
    "ASHLAND": (38.5465, -82.7381, "HTS"),           # Huntington/Ashland
    "ST. CLOUD": (45.5465, -94.0593, "STC"),         # St. Cloud, MN
    "INTERNATIONAL FALLS": (48.5662, -93.4031, "INL"), # International Falls, MN
}


def normalize_city(city_name):
    """Нормализует название города для матчинга."""
    if pd.isna(city_name):
        return ""
    # Берём часть до запятой, убираем лишнее
    city = str(city_name).split(',')[0].strip().upper()
    # Убираем слова типа "INTERNATIONAL", скобки и т.д.
    city = re.sub(r'\s*(INTERNATIONAL|REGIONAL|MUNICIPAL|AIRPORT|METRO|AREA).*', '', city)
    city = re.sub(r'\s*\(.*\)', '', city)
    city = re.sub(r'\s*/.*', '', city)  # "Ithaca/Cortland" -> "Ithaca"
    return city.strip()


def load_airports_with_cities(filepath):
    """Загружает аэропорты с городами из air.txt."""
    columns = [
        'id', 'name', 'city', 'country', 'iata', 'icao',
        'latitude', 'longitude', 'altitude', 'timezone_offset',
        'dst', 'timezone', 'type', 'source'
    ]
    
    df = pd.read_csv(filepath, names=columns, na_values=['\\N', ''])
    df = df.dropna(subset=['city', 'latitude', 'longitude'])
    
    # Фильтруем только США
    df_usa = df[df['country'] == 'United States'].copy()
    
    # Нормализуем города
    df_usa['city_norm'] = df_usa['city'].apply(normalize_city)
    
    print(f"✓ Загружено аэропортов США: {len(df_usa)}")
    
    return df_usa


def build_airport_mapping(parquet_files, airports_df):
    """
    Создаёт маппинг: origin_id → (latitude, longitude)
    на основе матчинга origin_city_name с городами из справочника.
    """
    # Собираем уникальные пары (origin_id, origin_city_name)
    all_pairs = []
    
    for f in parquet_files[:5]:  # Достаточно первых 5 файлов
        df = pd.read_parquet(f, columns=['origin', 'origin_city_name'])
        pairs = df[['origin', 'origin_city_name']].drop_duplicates()
        all_pairs.append(pairs)
    
    unique_pairs = pd.concat(all_pairs).drop_duplicates()
    unique_pairs['city_norm'] = unique_pairs['origin_city_name'].apply(normalize_city)
    
    print(f"✓ Уникальных аэропортов в данных: {len(unique_pairs)}")
    
    # Создаём словарь город → координаты (берём первый аэропорт в городе)
    city_to_coords = {}
    for _, row in airports_df.iterrows():
        city = row['city_norm']
        if city and city not in city_to_coords:
            city_to_coords[city] = (row['latitude'], row['longitude'], row.get('iata', ''))
    
    # Добавляем ручной маппинг (перезаписывает автоматический если есть)
    for city, coords in MANUAL_CITY_COORDS.items():
        city_to_coords[city] = coords
    
    # Матчим
    mapping = {}
    matched = 0
    unmatched = []
    
    for _, row in unique_pairs.iterrows():
        origin_id = row['origin']
        city_norm = row['city_norm']
        
        if city_norm in city_to_coords:
            lat, lon, iata = city_to_coords[city_norm]
            mapping[origin_id] = (lat, lon, iata)
            matched += 1
        else:
            unmatched.append((origin_id, row['origin_city_name'], city_norm))
    
    print(f"✓ Сматчено: {matched}, не найдено: {len(unmatched)}")
    
    if unmatched and len(unmatched) <= 20:
        print(f"  Не найдены города: {[u[1] for u in unmatched[:10]]}")
    
    return mapping


# =============================================
# 2. ПОЛУЧЕНИЕ ПОГОДЫ
# =============================================

def fetch_weather_for_location(location_id, lat, lon, start_date, end_date):
    """Загружает погоду для одной локации."""
    url = "https://archive-api.open-meteo.com/v1/archive"
    
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date.strftime("%Y-%m-%d"),
        "end_date": end_date.strftime("%Y-%m-%d"),
        "hourly": "temperature_2m,precipitation,wind_speed_10m,surface_pressure,visibility,cloud_cover",
        "timezone": "UTC"
    }
    
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.get(url, params=params, timeout=30)
            
            if resp.status_code == 429:
                wait_time = 180 * (attempt + 1)  # 180, 360, 540 сек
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
                "visibility": hourly.get("visibility"),
                "cloud_cover": hourly.get("cloud_cover")
            })
            
            df["origin"] = location_id
            return df
            
        except Exception as e:
            print(f"  ⚠ Попытка {attempt+1}: {e}")
            sleep(30 * (attempt + 1))
    
    return None


def download_all_weather(airport_mapping, start_date, end_date, cache_file=None):
    """Загружает погоду для всех аэропортов. Поддерживает дозагрузку."""
    
    existing_origins = set()
    existing_weather = None
    
    # Проверяем существующий кэш
    if cache_file and os.path.exists(cache_file):
        print(f"✓ Найден существующий кэш: {cache_file}")
        existing_weather = pd.read_parquet(cache_file)
        existing_origins = set(existing_weather["origin"].unique())
        print(f"  В кэше уже есть {len(existing_origins)} аэропортов")
    
    # Определяем, что нужно дозагрузить
    to_fetch = {k: v for k, v in airport_mapping.items() if k not in existing_origins}
    
    if not to_fetch:
        print("✓ Все аэропорты уже в кэше!")
        return existing_weather
    
    print(f"✓ Нужно дозагрузить: {len(to_fetch)} аэропортов")
    print(f"  Период: {start_date.date()} — {end_date.date()}")
    
    all_weather = []
    
    for i, (origin_id, (lat, lon, iata)) in enumerate(to_fetch.items(), 1):
        label = iata if iata else f"ID={origin_id}"
        print(f"  [{i}/{len(to_fetch)}] {label}...", end=" ", flush=True)
        
        df = fetch_weather_for_location(origin_id, lat, lon, start_date, end_date)
        
        if df is not None and not df.empty:
            all_weather.append(df)
            print(f"✓ {len(df)} записей")
        else:
            print("✗")
        
        sleep(API_DELAY)
    
    # Объединяем с существующим кэшем
    if all_weather:
        new_weather = pd.concat(all_weather, ignore_index=True)
        if existing_weather is not None:
            weather_df = pd.concat([existing_weather, new_weather], ignore_index=True)
        else:
            weather_df = new_weather
    else:
        weather_df = existing_weather if existing_weather is not None else pd.DataFrame()
    
    # Сохраняем обновлённый кэш
    if cache_file and not weather_df.empty:
        weather_df.to_parquet(cache_file, index=False)
        print(f"✓ Кэш обновлён: {cache_file}")
    
    return weather_df


# =============================================
# 3. ОБРАБОТКА РЕЙСОВ
# =============================================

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


def merge_weather(flights_df, weather_df):
    """Добавляет погоду к рейсам."""
    weather_cols = ["temp", "prcp", "wspd", "pres", "visibility", "cloud_cover"]
    
    if weather_df.empty:
        for col in weather_cols:
            flights_df[col] = None
        return flights_df
    
    # Убеждаемся, что origin — числовой
    flights_df["origin"] = pd.to_numeric(flights_df["origin"], errors="coerce")
    weather_df["origin"] = pd.to_numeric(weather_df["origin"], errors="coerce")
    
    # Datetime вылета
    flights_df["dep_dt"] = flights_df.apply(parse_departure_time, axis=1)
    flights_df["dep_hour"] = flights_df["dep_dt"].dt.floor("H")
    
    # Подготовка погоды
    weather_merge = weather_df.copy()
    weather_merge["dep_hour"] = pd.to_datetime(weather_merge["datetime"]).dt.floor("H")
    
    # Merge
    merged = flights_df.merge(
        weather_merge[["origin", "dep_hour"] + weather_cols],
        on=["origin", "dep_hour"],
        how="left"
    )
    
    merged = merged.drop(columns=["dep_dt", "dep_hour"], errors="ignore")
    
    return merged


# =============================================
# 4. MAIN
# =============================================

def main():
    print("=" * 60)
    print("ДОБАВЛЕНИЕ ПОГОДНЫХ ДАННЫХ К АВИАРЕЙСАМ (v2)")
    print("=" * 60)
    
    os.makedirs(PARQUET_OUTPUT_DIR, exist_ok=True)
    
    # 1. Загружаем справочник аэропортов
    print("\n[1/6] Загрузка справочника аэропортов...")
    if not os.path.exists(AIRPORTS_FILE):
        print(f"⚠ Файл {AIRPORTS_FILE} не найден!")
        return
    airports_df = load_airports_with_cities(AIRPORTS_FILE)
    
    # 2. Находим parquet файлы
    print("\n[2/6] Поиск parquet файлов...")
    files = sorted(glob.glob(f"{PARQUET_INPUT_DIR}/part_*.parquet"))
    if not files:
        files = sorted(glob.glob(f"{PARQUET_INPUT_DIR}/*.parquet"))
    
    # Исключаем уже обработанные
    files = [f for f in files if "_weather" not in f]
    
    if not files:
        print(f"⚠ Файлы не найдены!")
        return
    print(f"✓ Найдено файлов: {len(files)}")
    
    # 3. Создаём маппинг ID → координаты
    print("\n[3/6] Создание маппинга аэропортов...")
    airport_mapping = build_airport_mapping(files, airports_df)
    
    if not airport_mapping:
        print("⚠ Не удалось создать маппинг!")
        return
    
    # 4. Определяем диапазон дат (сканируем ВСЕ файлы)
    print("\n[4/6] Анализ дат...")
    min_date = None
    max_date = None
    
    for f in files:
        df = pd.read_parquet(f, columns=["fl_date"])
        dates = pd.to_datetime(df["fl_date"])
        file_min = dates.min()
        file_max = dates.max()
        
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
    
    # 6. Обрабатываем файлы
    print("\n[6/6] Обработка файлов...")
    print("-" * 60)
    
    total_rows = 0
    total_weather = 0
    
    for i, f in enumerate(files, 1):
        basename = os.path.basename(f)
        print(f"[{i}/{len(files)}] {basename}...", end=" ", flush=True)
        
        df = pd.read_parquet(f)
        rows = len(df)
        total_rows += rows
        
        df = merge_weather(df, weather_df)
        
        filled = df["temp"].notna().sum()
        total_weather += filled
        pct = filled / rows * 100 if rows > 0 else 0
        
        out = os.path.join(PARQUET_OUTPUT_DIR, basename.replace(".parquet", "_weather.parquet"))
        df.to_parquet(out, index=False)
        
        print(f"✓ {pct:.0f}% с погодой")
    
    # Итог
    print("\n" + "=" * 60)
    print("ГОТОВО!")
    print("=" * 60)
    pct = total_weather / total_rows * 100 if total_rows > 0 else 0
    print(f"\nОбработано: {total_rows:,} строк")
    print(f"С погодой: {total_weather:,} ({pct:.1f}%)")
    print(f"\nРезультаты: {PARQUET_OUTPUT_DIR}/")


if __name__ == "__main__":
    main()