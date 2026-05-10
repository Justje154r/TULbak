# Flight Delay Prediction — Webová aplikace s mapou

## Struktura

```
flight_app/
├── prepare_web_data.py   ← spusťte JEDNOU (příprava dat)
├── app.py                ← Flask backend
├── templates/
│   └── index.html        ← Frontend (Leaflet.js + OpenStreetMap)
└── web_data/             ← vytvořeno skriptem prepare_web_data.py
    ├── airports.json
    ├── routes.json
    ├── schedule.json
    ├── metadata.json
    ├── encoding_maps.pkl
    ├── route_distances.pkl
    └── model.cbm
```

## Instalace

```bash
pip install flask catboost pandas numpy scikit-learn openpyxl
```

## Spuštění

### Krok 1 — Příprava dat (jednou)

Ujistěte se, že ve složce máte:
- `parquet_weather_v2/` — datová sada
- `vysledky_v5/catboost_v5.cbm` — natrénovaný model
- `air.xlsx` — souřadnice letišť (volitelné)

```bash
python prepare_web_data.py
```

### Krok 2 — Spuštění serveru

```bash
python app.py
```

Otevřete http://localhost:5000

## Funkce aplikace

### Tab "Mapa"
- Interaktivní mapa USA se všemi letišti
- Barva bodu = míra zpoždění letiště (zelená → červená)
- Velikost bodu = počet letů
- Filtrování podle letiště, dopravce, data
- Klik na letiště → popup se statistikami
- Klik na trasu → seznam letů s predikcí

### Tab "Hledání trasy"
- Zadejte odkud a kam
- Aplikace najde nejbezpečnější přímé lety
- Nabídne i přestupové trasy přes hlavní huby
- Seřazeno podle rizika zpoždění

### Tab "Predikce"
- Ruční zadání konkrétního letu
- Dopravce, letiště, datum, hodina
- Vrátí pravděpodobnost zpoždění + podrobnosti

## API Endpoints

| Endpoint | Metoda | Popis |
|----------|--------|-------|
| `/api/airports` | GET | Seznam letišť se souřadnicemi |
| `/api/routes?origin=JFK&airline=AA` | GET | Trasy s filtrováním |
| `/api/schedule?origin=JFK&date=2024-07-15` | GET | Rozvrh s predikcemi |
| `/api/predict` | POST | Predikce jednoho letu |
| `/api/safest-route?from=JFK&to=LAX&date=...` | GET | Nejbezpečnější trasa |
| `/api/carriers` | GET | Seznam dopravců |
