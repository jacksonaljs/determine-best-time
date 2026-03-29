"""
Smart Commute Prediction System
GCP Cloud Functions entry point: collect_data(request)

Architecture overview:
  - Collects real-time driving (per route) + transit travel times via Google Maps
  - Collects weather conditions + rain forecast via OpenWeather
  - Stores all records in Firestore (time-series accumulation)
  - Trains per-route Gradient Boosting models persisted in GCS (survives cold starts)
  - Retrains models at most once per day to avoid redundant compute
  - Sends personalized Telegram notifications per user based on their vehicle,
    commute window, and optionally their own home→office route
"""

import json
import math
from google.cloud import storage
import requests
import datetime
import firebase_admin
from firebase_admin import firestore
import logging
import pytz
import os
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
import holidays
import joblib

logging.basicConfig(level=logging.INFO)

def safe_divide(a, b):
    return a / b if b != 0 else 0

# ── Environment ───────────────────────────────────────────────────────────────

API_KEY              = os.environ.get('GOOGLE_MAPS_API_KEY')
TELEGRAM_BOT_TOKEN   = os.environ.get('TELEGRAM_BOT_TOKEN')
TELEGRAM_CHAT_IDS    = os.environ.get('TELEGRAM_CHAT_IDS')   # fallback if no users in config
OPENWEATHER_API_KEY  = os.environ.get('OPENWEATHER_API_KEY')
GCS_BUCKET_NAME      = os.environ.get('GCS_BUCKET_NAME')
CONFIG_FILE_NAME     = 'config.json'
GCS_MODEL_PREFIX     = 'models/'

if not all([API_KEY, TELEGRAM_BOT_TOKEN, OPENWEATHER_API_KEY, GCS_BUCKET_NAME]):
    raise ValueError("Missing required environment variables")

# Vehicle profiles — speed_factor is relative to the Maps driving baseline.
# Motorcycles are modelled as ~15% faster in heavy Bangalore traffic (lane-splitting).
VEHICLE_CONFIG = {
    'car':  {'speed_factor': 1.0,  'cost_per_km': 8.0, 'label': 'Car'},
    'bike': {'speed_factor': 0.85, 'cost_per_km': 3.0, 'label': 'Bike/Motorcycle'},
}
TRANSIT_COST_PER_KM      = 2.0   # ₹/km blended (bus + metro)
RAIN_FORECAST_THRESHOLD  = 0.5   # exclude bike if ≥50% rain probability during commute window
MIN_TRAIN_RECORDS        = 5     # minimum records before attempting to train a model

# ── GCS + Firebase init ───────────────────────────────────────────────────────

firebase_admin.initialize_app()
db             = firestore.client()
storage_client = storage.Client()


# ── Config ────────────────────────────────────────────────────────────────────

def load_config():
    bucket = storage_client.bucket(GCS_BUCKET_NAME)
    blob   = bucket.blob(CONFIG_FILE_NAME)
    return json.loads(blob.download_as_text())

CONFIG = load_config()


# ── Model persistence (GCS) ───────────────────────────────────────────────────
# Cloud Functions are stateless — local /tmp does not survive between cold starts.
# Models are stored in GCS so they persist and accumulate knowledge across every run.
# Retraining is skipped when a model was already trained today (saves compute + cost).

def _model_gcs_path(route_key: str) -> str:
    safe = route_key.replace(' ', '_').replace('/', '_')
    return f"{GCS_MODEL_PREFIX}model_{safe}.joblib"

def should_retrain(route_key: str) -> bool:
    """Return True if the model for this route has not been trained today (IST)."""
    try:
        bucket = storage_client.bucket(GCS_BUCKET_NAME)
        blob   = bucket.blob(_model_gcs_path(route_key))
        if not blob.exists():
            return True
        blob.reload()
        ist_tz       = pytz.timezone('Asia/Kolkata')
        today_ist    = datetime.datetime.now(ist_tz).date()
        last_updated = blob.updated.astimezone(ist_tz).date()
        return last_updated < today_ist
    except Exception as e:
        logging.warning(f"could not check model age for '{route_key}': {e}")
        return True

def load_or_create_model(route_key: str):
    """Load model from GCS if it exists, otherwise return a fresh Gradient Boosting model."""
    local_path = f"/tmp/model_{route_key.replace(' ', '_')}.joblib"
    try:
        bucket = storage_client.bucket(GCS_BUCKET_NAME)
        blob   = bucket.blob(_model_gcs_path(route_key))
        if blob.exists():
            blob.download_to_filename(local_path)
            logging.info(f"Loaded model '{route_key}' from GCS.")
            return joblib.load(local_path)
    except Exception as e:
        logging.warning(f"Could not load model '{route_key}' from GCS: {e}")
    return GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.05, max_depth=4,
        subsample=0.8, random_state=42
    )

def save_model(model, route_key: str):
    """Persist the trained model to GCS."""
    local_path = f"/tmp/model_{route_key.replace(' ', '_')}.joblib"
    gcs_path   = _model_gcs_path(route_key)
    joblib.dump(model, local_path)
    try:
        bucket = storage_client.bucket(GCS_BUCKET_NAME)
        bucket.blob(gcs_path).upload_from_filename(local_path)
        logging.info(f"Saved model '{route_key}' to GCS.")
    except Exception as e:
        logging.error(f"Could not save model '{route_key}' to GCS: {e}")


# ── Google Maps ───────────────────────────────────────────────────────────────

def get_transit_time(origin: str, destination: str):
    """Fetch current transit (bus/metro) travel time. Returns minutes or None."""
    params = {
        "origin": origin, "destination": destination,
        "departure_time": int(time.time()),
        "mode": "transit", "key": API_KEY, "unique": int(time.time())
    }
    try:
        r = requests.get("https://maps.googleapis.com/maps/api/directions/json", params=params)
        r.raise_for_status()
        data = r.json()
        if data['status'] == 'OK' and data['routes']:
            return data['routes'][0]['legs'][0]['duration']['value'] / 60
        logging.warning(f"Transit API: {data.get('status')}")
        return None
    except requests.RequestException as e:
        logging.error(f"Transit API error: {e}")
        return None

def get_travel_time(origin: str, destination: str, waypoints: str):
    """Fetch real-time driving travel time and distance for a specific waypoint route.
    Returns (minutes, km) tuple."""
    params = {
        "origin": origin, "destination": destination,
        "departure_time": "now", "waypoints": waypoints,
        "traffic_model": "best_guess", "key": API_KEY, "unique": int(time.time())
    }
    try:
        r = requests.get("https://maps.googleapis.com/maps/api/directions/json", params=params)
        r.raise_for_status()
        data = r.json()
        if data['status'] == 'OK':
            leg          = data['routes'][0]['legs'][0]
            travel_time  = leg['duration_in_traffic']['value'] / 60
            distance_km  = leg['distance']['value'] / 1000
            return travel_time, distance_km
        raise Exception(f"Maps API error: {data['status']}")
    except requests.RequestException as e:
        logging.error(f"Maps API error: {e}")
        raise


# ── Weather ───────────────────────────────────────────────────────────────────

def get_weather_data(lat: float, lon: float):
    """Fetch current conditions (condition, temp, rain_mm, is_good_time)."""
    url = (f"http://api.openweathermap.org/data/2.5/weather"
           f"?lat={lat}&lon={lon}&appid={OPENWEATHER_API_KEY}&units=metric")
    try:
        r = requests.get(url)
        r.raise_for_status()
        data        = r.json()
        condition   = data['weather'][0]['main']
        temperature = data['main']['temp']
        rain_mm     = data.get('rain', {}).get('1h', 0.0)
        is_good     = condition not in ['Rain', 'Snow', 'Thunderstorm'] and 10 <= temperature <= 30
        return {'condition': condition, 'temperature': temperature,
                'rain_mm': rain_mm, 'is_good_time': is_good}
    except Exception as e:
        logging.error(f"Weather API error: {e}")
        return None

def get_rain_forecast(lat: float, lon: float, commute_window: dict) -> float:
    """
    Return the maximum rain probability (pop, 0.0–1.0) across all 3-hour forecast
    slots that fall within the user's commute window (uses OpenWeather free forecast API).
    """
    url = (f"http://api.openweathermap.org/data/2.5/forecast"
           f"?lat={lat}&lon={lon}&appid={OPENWEATHER_API_KEY}&units=metric&cnt=8")
    try:
        r = requests.get(url)
        r.raise_for_status()
        data     = r.json()
        ist_tz   = pytz.timezone('Asia/Kolkata')
        cw_start = int(commute_window['start'].split(':')[0])
        cw_end   = int(commute_window['end'].split(':')[0])
        max_pop  = 0.0
        for entry in data.get('list', []):
            dt  = datetime.datetime.fromtimestamp(entry['dt'], tz=ist_tz)
            if cw_start <= dt.hour <= cw_end:
                max_pop = max(max_pop, entry.get('pop', 0.0))
        return max_pop
    except Exception as e:
        logging.warning(f"Rain forecast error: {e}")
        return 0.0


# ── Holidays ──────────────────────────────────────────────────────────────────

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return the great-circle distance in km between two lat/lon points."""
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2))
         * math.sin(dlon / 2) ** 2)
    return R * 2 * math.asin(math.sqrt(a))

def is_special_day(date) -> bool:
    return date in holidays.IN(prov=CONFIG['state'], years=date.year)


# ── ML: historical analysis & prediction ──────────────────────────────────────

FEATURES = [
    'day_of_week',    # 0 = Monday … 6 = Sunday
    'sin_time',       # circular encoding of hour — handles midnight wraparound
    'cos_time',
    'is_weekend',     # binary Saturday/Sunday flag
    'weather_is_bad', # binary Rain/Snow/Thunderstorm flag
    'rain_mm',        # actual rain volume (mm/hr) — more granular than binary flag
    'temperature',    # ambient temperature in °C
    'is_special_day', # Karnataka public holiday flag
]

def _parse_latlon(coord_str: str):
    """Parse 'lat, lon' string into (float, float)."""
    parts = coord_str.split(',')
    return float(parts[0].strip()), float(parts[1].strip())

def _fetch_records_for_pair(origin: str, destination: str, ist_tz) -> list:
    """Fetch raw Firestore docs for an exact (origin, destination) pair."""
    project_start = datetime.datetime(2023, 1, 1, tzinfo=ist_tz)
    query = (db.collection('travel_times')
             .where('origin', '==', origin)
             .where('destination', '==', destination)
             .where('timestamp', '>=', project_start)
             .stream())
    rows = []
    for doc in query:
        d  = doc.to_dict()
        ts = d['timestamp'].astimezone(ist_tz)
        rows.append({
            'timestamp':         ts,
            'day_of_week':       ts.weekday(),
            'hour':              ts.hour,
            'minute':            ts.minute,
            'route':             d['route'],
            'travel_time':       d['travel_time'],
            'weather_condition': d.get('weather_condition', 'Unknown'),
            'temperature':       float(d.get('temperature', 25.0)),
            'rain_mm':           float(d.get('rain_mm', 0.0)),
            'is_special_day':    bool(d.get('is_special_day', False)),
            '_seed':             False,   # direct match
        })
    return rows

def find_similar_route_pairs(origin: str, destination: str) -> list:
    """
    Warm-start support: scan the route_index Firestore collection for known
    (origin, destination) pairs whose origin is within `route_similarity_km`
    of the new origin AND whose destination is within the same threshold.

    Returns a list of (origin_str, destination_str) tuples that are close matches.
    Threshold is read from config['route_similarity_km'] (default 5 km).
    """
    threshold_km = float(CONFIG.get('route_similarity_km', 5.0))
    new_olat, new_olon = _parse_latlon(origin)
    new_dlat, new_dlon = _parse_latlon(destination)

    similar = []
    try:
        index_docs = db.collection('route_index').stream()
        for doc in index_docs:
            d = doc.to_dict()
            existing_origin      = d.get('origin', '')
            existing_destination = d.get('destination', '')
            if (existing_origin == origin and existing_destination == destination):
                continue  # exact match handled separately
            try:
                e_olat, e_olon = _parse_latlon(existing_origin)
                e_dlat, e_dlon = _parse_latlon(existing_destination)
                origin_dist = haversine_km(new_olat, new_olon, e_olat, e_olon)
                dest_dist   = haversine_km(new_dlat, new_dlon, e_dlat, e_dlon)
                if origin_dist <= threshold_km and dest_dist <= threshold_km:
                    similar.append((existing_origin, existing_destination, origin_dist, dest_dist))
                    logging.info(
                        f"Warm-start: similar route found — origin {origin_dist:.1f} km away, "
                        f"destination {dest_dist:.1f} km away"
                    )
            except Exception:
                pass
    except Exception as e:
        logging.warning(f"Could not query route_index: {e}")
    return similar

def update_route_index(origin: str, destination: str, route_names: list):
    """
    Upsert an entry in the route_index collection so future users with
    nearby routes can discover and seed from this history.
    """
    key = f"{origin.replace(' ', '')}_{destination.replace(' ', '')}"
    try:
        db.collection('route_index').document(key).set({
            'origin':      origin,
            'destination': destination,
            'routes':      route_names,
            'updated_at':  datetime.datetime.now(pytz.timezone('Asia/Kolkata')),
        }, merge=True)
    except Exception as e:
        logging.warning(f"Could not update route_index: {e}")

def load_historical_records(origin: str, destination: str) -> pd.DataFrame:
    """
    Load all Firestore records for a specific origin→destination pair.

    Warm-start: if the pair has fewer than `MIN_TRAIN_RECORDS` records, the system
    checks the route_index for existing routes whose origin and destination are within
    `route_similarity_km` (config, default 5 km). If found, their historical records
    are included as seed data — marked with `_seed=True` so they can be distinguished.
    This means a user who changes home address (new lat/lon) immediately benefits from
    patterns already learned on nearby routes (same highway, similar commute corridor)
    rather than waiting weeks for enough fresh data.
    """
    ist_tz = pytz.timezone('Asia/Kolkata')
    rows   = _fetch_records_for_pair(origin, destination, ist_tz)

    if len(rows) < MIN_TRAIN_RECORDS:
        logging.info(
            f"Only {len(rows)} records for ({origin}, {destination}) — "
            f"searching for nearby routes to warm-start the model."
        )
        similar_pairs = find_similar_route_pairs(origin, destination)
        for sim_origin, sim_dest, o_dist, d_dist in similar_pairs:
            seed_rows = _fetch_records_for_pair(sim_origin, sim_dest, ist_tz)
            for row in seed_rows:
                row['_seed'] = True
                row['route'] = f"{row['route']} (seed ~{o_dist:.1f}km)"
            rows.extend(seed_rows)
            logging.info(f"Added {len(seed_rows)} seed records from similar route.")

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df['sin_time']       = np.sin(2 * np.pi * df['hour'] / 24)
    df['cos_time']       = np.cos(2 * np.pi * df['hour'] / 24)
    df['is_weekend']     = df['day_of_week'].isin([5, 6]).astype(int)
    df['weather_is_bad'] = df['weather_condition'].isin(['Rain', 'Snow', 'Thunderstorm']).astype(int)
    return df

def analyze_routes(records_df: pd.DataFrame, route_names: list, commute_window: dict,
                   now_ist, weather_data: dict) -> dict:
    """
    For each route in route_names, train (or load) a Gradient Boosting model and
    return predictions for the user's upcoming commute window hours.

    Model: GradientBoostingRegressor — sequential tree boosting that corrects
    residuals from prior trees, consistently outperforming Random Forest on
    structured tabular data at the cost of slightly longer training time.
    Subsample=0.8 adds stochastic regularisation to reduce overfitting.
    """
    if records_df.empty:
        return {}

    cw_start = datetime.datetime.strptime(commute_window['start'], '%H:%M').time()
    cw_end   = datetime.datetime.strptime(commute_window['end'], '%H:%M').time()
    filtered = records_df[
        records_df['route'].isin(route_names) &
        (records_df['timestamp'].apply(lambda ts: cw_start <= ts.time() <= cw_end))
    ]

    # Dynamic prediction window: next 3 hours from now, within commute window
    cw_start_h = int(commute_window['start'].split(':')[0])
    cw_end_h   = int(commute_window['end'].split(':')[0])
    upcoming_hours = [
        h for h in range(now_ist.hour + 1, now_ist.hour + 4)
        if cw_start_h <= h <= cw_end_h
    ]
    if not upcoming_hours:
        upcoming_hours = list(range(cw_start_h, min(cw_start_h + 3, cw_end_h + 1)))

    current_rain_mm = float(weather_data.get('rain_mm', 0.0)) if weather_data else 0.0

    results = {}
    for route in route_names:
        route_df = filtered[filtered['route'] == route]
        if len(route_df) < MIN_TRAIN_RECORDS:
            logging.info(f"Route '{route}': only {len(route_df)} records — need {MIN_TRAIN_RECORDS}. Skipping.")
            continue

        X = route_df[FEATURES].astype(float)
        y = route_df['travel_time'].astype(float)

        route_key = f"{route}"
        model     = load_or_create_model(route_key)

        if should_retrain(route_key):
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            model.fit(X_train, y_train)
            save_model(model, route_key)
            y_pred = model.predict(X_test)
            mae    = mean_absolute_error(y_test, y_pred)
            logging.info(f"Route '{route}': retrained — MAE {mae:.2f} min, {len(route_df)} records.")
        else:
            # Model trained today — just predict, no retraining needed
            mae = None
            logging.info(f"Route '{route}': skipping retrain (already trained today).")

        pred_df = pd.DataFrame([{
            'day_of_week':    now_ist.weekday(),
            'hour':           h,
            'minute':         0,
            'is_weekend':     int(now_ist.weekday() in [5, 6]),
            'is_special_day': int(is_special_day(now_ist.date())),
            'sin_time':       np.sin(2 * np.pi * h / 24),
            'cos_time':       np.cos(2 * np.pi * h / 24),
            'weather_is_bad': int(weather_data['condition'] in ['Rain', 'Snow', 'Thunderstorm']) if weather_data else 0,
            'rain_mm':        current_rain_mm,
            'temperature':    float(weather_data['temperature']) if weather_data else 25.0,
        } for h in upcoming_hours])

        predictions = model.predict(pred_df[FEATURES].astype(float))

        feature_importance = pd.DataFrame({
            'feature':    FEATURES,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)

        results[route] = {
            'avg_travel_time':    route_df['travel_time'].mean(),
            'travel_time_stdev':  route_df['travel_time'].std(),
            'predicted_times':    dict(zip(
                pred_df['hour'].astype(str) + ':00', predictions
            )),
            'model_mae':          mae,
            'total_records':      len(route_df),
            'feature_importance': feature_importance.to_dict('records'),
        }
    return results


# ── Users & messaging ─────────────────────────────────────────────────────────

def get_users() -> list:
    """
    Return list of user dicts. Each user may optionally define:
      - commute_window: {"start": "08:30", "end": "10:30"}  (overrides global time_window)
      - origin, destination, routes                          (overrides global route config)
      - vehicle: "car" | "bike" | ["car", "bike"]
    Falls back to TELEGRAM_CHAT_IDS env var if no users defined in config.
    """
    if CONFIG.get('users'):
        return CONFIG['users']
    return [
        {'chat_id': cid.strip(), 'name': None, 'vehicle': 'car'}
        for cid in (TELEGRAM_CHAT_IDS or '').split(',') if cid.strip()
    ]

def compute_vehicle_estimate(base_drive_minutes: float, distance_km: float, vehicle_type: str) -> dict:
    cfg = VEHICLE_CONFIG.get(vehicle_type, VEHICLE_CONFIG['car'])
    return {
        'time':  base_drive_minutes * cfg['speed_factor'],
        'cost':  distance_km * cfg['cost_per_km'],
        'label': cfg['label'],
    }

def build_personal_block(user: dict, best_drive_minutes, distance_km: float,
                         transit_time, weather_data: dict, rain_forecast_pop: float = 0.0) -> str:
    """
    Build the personalized commute section for one user.
    - Excludes bike if current weather is bad OR rain is forecast during their commute window.
    - Surfaces the fastest and cheapest mode separately (they often differ).
    """
    name     = user.get('name')
    greeting = f"Hi {name}!" if name else "Your commute:"
    raw_v    = user.get('vehicle', 'car')
    user_v   = raw_v if isinstance(raw_v, list) else [raw_v]

    rain_forecasted  = rain_forecast_pop >= RAIN_FORECAST_THRESHOLD
    is_bad_weather   = (weather_data and not weather_data['is_good_time']) or rain_forecasted
    available_v      = [v for v in user_v if not (v == 'bike' and is_bad_weather)]
    bike_excluded    = len(available_v) < len(user_v)

    block = f"\n--- {greeting} ---\n"
    block += f"Distance: ~{distance_km:.1f} km\n"

    if bike_excluded:
        if rain_forecasted:
            block += f"⚠️  Bike excluded — {int(rain_forecast_pop * 100)}% rain forecast during your commute window.\n"
        else:
            block += "⚠️  Bike excluded — adverse weather detected.\n"

    options: dict = {}
    for v in available_v:
        est       = compute_vehicle_estimate(best_drive_minutes, distance_km, v)
        options[v] = est
        block     += f"  {est['label']}: ~{est['time']:.0f} min | ~₹{est['cost']:.0f}\n"

    if transit_time is not None:
        transit_cost       = distance_km * TRANSIT_COST_PER_KM
        options['transit'] = {'time': transit_time, 'cost': transit_cost, 'label': 'Public Transit'}
        block             += f"  Public Transit: ~{transit_time:.0f} min | ~₹{transit_cost:.0f}\n"

    if options:
        fastest  = min(options.values(), key=lambda x: x['time'])
        cheapest = min(options.values(), key=lambda x: x['cost'])
        block   += "\n"
        if fastest['label'] == cheapest['label']:
            block += f"→ Best pick: {fastest['label']} — fastest and cheapest.\n"
        else:
            block += f"→ Fastest:  {fastest['label']} (~{fastest['time']:.0f} min)\n"
            block += f"→ Cheapest: {cheapest['label']} (~₹{cheapest['cost']:.0f})\n"

    return block

def send_message_to_user(chat_id: str, message: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    try:
        r = requests.post(url, data={"chat_id": chat_id, "text": message})
        r.raise_for_status()
        logging.info(f"Message sent to chat ID: {chat_id}")
    except requests.RequestException as e:
        logging.error(f"Error sending to {chat_id}: {e}")

def send_telegram_message(message: str):
    """Broadcast to TELEGRAM_CHAT_IDS (legacy fallback)."""
    for cid in [c.strip() for c in (TELEGRAM_CHAT_IDS or '').split(',') if c.strip()]:
        send_message_to_user(cid, message)


# ── "Left" command — suppress messages without stopping data collection ────────
# When a user sends "left" or "/left" to the bot, the scheduled runs continue
# collecting and storing data (so the model keeps learning) but skip sending
# that user any further messages for the rest of today.
# The flag resets automatically at midnight IST because the Firestore key
# includes today's date.

def _today_ist() -> str:
    return datetime.datetime.now(pytz.timezone('Asia/Kolkata')).date().isoformat()

def mark_user_left(chat_id: str):
    """Record that this user has left for the day — messages will be suppressed."""
    db.collection('user_status').document(f"{chat_id}_{_today_ist()}").set({
        'chat_id':  chat_id,
        'date':     _today_ist(),
        'left':     True,
        'left_at':  datetime.datetime.now(pytz.timezone('Asia/Kolkata')),
    })
    logging.info(f"User {chat_id} marked as left for today.")

def has_user_left_today(chat_id: str) -> bool:
    """Return True if the user has already indicated they have left today."""
    doc = db.collection('user_status').document(f"{chat_id}_{_today_ist()}").get()
    return doc.exists and doc.to_dict().get('left', False)


# ── Telegram webhook — handle incoming user messages ──────────────────────────
# Telegram sends a POST request to your function URL for every message the bot
# receives. The scheduled trigger (Cloud Scheduler) sends a GET request.
# The function distinguishes between the two by checking request.method.

def handle_telegram_message(request) -> tuple:
    """
    Handle an incoming message forwarded by Telegram's webhook.
    Supported commands:
      left / /left  → suppress further messages for this user today
    Always returns HTTP 200 so Telegram does not retry delivery.
    """
    try:
        data = request.get_json(silent=True)
        if not data:
            return 'OK', 200

        message = data.get('message') or data.get('edited_message')
        if not message:
            return 'OK', 200

        chat_id = str(message['chat']['id'])
        text    = message.get('text', '').strip().lower()

        if text in ('left', '/left'):
            if not has_user_left_today(chat_id):
                mark_user_left(chat_id)
                send_message_to_user(
                    chat_id,
                    "Got it! I won't send you any more updates today. "
                    "Data collection continues in the background so the model keeps learning. "
                    "Safe travels! 🚗"
                )
            else:
                send_message_to_user(chat_id, "Already noted — no more messages from me today. See you tomorrow!")
        else:
            send_message_to_user(
                chat_id,
                "Hi! Send 'left' when you've left for the office and I'll stop sending updates for today."
            )

        return 'OK', 200

    except Exception as e:
        logging.error(f"Error handling Telegram message: {e}")
        return 'OK', 200   # Always 200 — never let Telegram retry indefinitely


# ── Route config helpers ──────────────────────────────────────────────────────

def resolve_user_route_config(user: dict) -> dict:
    """Return the effective origin, destination, routes, and commute_window for a user."""
    return {
        'origin':         user.get('origin', CONFIG['origin']),
        'destination':    user.get('destination', CONFIG['destination']),
        'routes':         user.get('routes', CONFIG['routes']),
        'commute_window': user.get('commute_window', CONFIG['time_window']),
    }

def get_all_route_segments() -> list:
    """
    Collect ALL unique (origin, destination, route_name, waypoints) combinations
    across global config and all user-specific configs, deduplicating by key.
    """
    seen    = set()
    segments = []
    sources  = [
        {'origin': CONFIG['origin'], 'destination': CONFIG['destination'],
         'routes': CONFIG['routes']}
    ] + [
        {'origin': u.get('origin', CONFIG['origin']),
         'destination': u.get('destination', CONFIG['destination']),
         'routes': u.get('routes', CONFIG['routes'])}
        for u in CONFIG.get('users', []) if u.get('routes') or u.get('origin')
    ]
    for src in sources:
        for route in src['routes']:
            key = (src['origin'], src['destination'], route['route_name'])
            if key not in seen:
                seen.add(key)
                segments.append({
                    'origin':      src['origin'],
                    'destination': src['destination'],
                    'route_name':  route['route_name'],
                    'waypoints':   route['waypoints'],
                })
    return segments


# ── Main entry point ──────────────────────────────────────────────────────────

def collect_data(request):
    # Telegram sends POST for incoming messages; Cloud Scheduler sends GET.
    if request is not None and getattr(request, 'method', 'GET') == 'POST':
        return handle_telegram_message(request)

    try:
        global CONFIG
        CONFIG = load_config()

        ist_tz  = pytz.timezone('Asia/Kolkata')
        now_ist = datetime.datetime.now(ist_tz)

        # Use global origin for weather (representative location)
        global_lat, global_lon = map(float, CONFIG['origin'].split(','))
        weather_data = get_weather_data(global_lat, global_lon)
        is_special   = is_special_day(now_ist.date())

        # Transit: global origin→destination
        transit_time = get_transit_time(CONFIG['origin'], CONFIG['destination'])
        if transit_time is not None:
            logging.info(f"Transit time: {transit_time:.2f} min")
        else:
            logging.warning("Transit time unavailable.")

        # ── Collect driving data for ALL routes across all users ──────────────
        all_segments        = get_all_route_segments()
        collected: dict     = {}   # key: (origin, dest, route_name) → {travel_time, distance_km}

        for seg in all_segments:
            try:
                travel_time, distance_km = get_travel_time(
                    seg['origin'], seg['destination'], seg['waypoints']
                )
                record = {
                    'timestamp':         now_ist,
                    'origin':            seg['origin'],
                    'destination':       seg['destination'],
                    'route':             seg['route_name'],
                    'travel_time':       travel_time,
                    'distance_km':       distance_km,
                    'weather_condition': weather_data['condition'] if weather_data else 'Unknown',
                    'temperature':       weather_data['temperature'] if weather_data else 0,
                    'rain_mm':           weather_data.get('rain_mm', 0.0) if weather_data else 0.0,
                    'is_special_day':    is_special,
                    'transit_time':      transit_time,
                }
                db.collection('travel_times').add(record)
                collected[(seg['origin'], seg['destination'], seg['route_name'])] = {
                    'travel_time': travel_time, 'distance_km': distance_km
                }
                logging.info(f"Collected '{seg['route_name']}': {travel_time:.1f} min, {distance_km:.1f} km")
            except Exception as e:
                logging.error(f"Error collecting route '{seg['route_name']}': {e}")

        # ── Update route index so nearby routes can seed each other ──────────
        # Group collected segments by (origin, destination) and upsert the index
        from collections import defaultdict
        od_routes: dict = defaultdict(list)
        for seg in all_segments:
            od_routes[(seg['origin'], seg['destination'])].append(seg['route_name'])
        for (orig, dest), rnames in od_routes.items():
            update_route_index(orig, dest, rnames)

        # ── Cache Firestore records per (origin, destination) pair ────────────
        records_cache: dict = {}

        def get_records(origin, destination):
            key = (origin, destination)
            if key not in records_cache:
                records_cache[key] = load_historical_records(origin, destination)
            return records_cache[key]

        # ── Build and send a personalized message per user ────────────────────
        for user in get_users():
            cfg = resolve_user_route_config(user)
            user_origin      = cfg['origin']
            user_destination = cfg['destination']
            user_routes      = [r['route_name'] for r in cfg['routes']]
            user_cw          = cfg['commute_window']

            # Rain forecast for this user's commute window
            user_lat, user_lon = map(float, user_origin.split(','))
            user_rain_pop = get_rain_forecast(user_lat, user_lon, user_cw)

            records_df      = get_records(user_origin, user_destination)
            historical_data = analyze_routes(
                records_df, user_routes, user_cw, now_ist, weather_data
            )

            # Build shared analysis block
            if historical_data:
                msg = "Commute Analysis:\n\n"
                for route, data in historical_data.items():
                    seg_key    = (user_origin, user_destination, route)
                    current_t  = collected.get(seg_key, {}).get('travel_time')
                    msg += f"Route: {route}\n"
                    if current_t:
                        msg += f"Current: {current_t:.1f} min\n"
                    msg += (f"Historical avg: {data['avg_travel_time']:.1f} ± "
                            f"{data['travel_time_stdev']:.1f} min  ({data['total_records']} records)\n")
                    msg += "Predicted:\n"
                    for hour, pred in data['predicted_times'].items():
                        msg += f"  {hour}: {pred:.1f} min\n"
                    if data['model_mae'] is not None:
                        msg += f"Model accuracy (MAE): {data['model_mae']:.1f} min\n"
                    msg += "Key factors:\n"
                    for f in data['feature_importance'][:3]:
                        msg += f"  {f['feature']}: {f['importance']:.2f}\n"
                    msg += "\n"

                best_route = min(
                    historical_data,
                    key=lambda r: min(historical_data[r]['predicted_times'].values())
                )
                best_time = min(
                    historical_data[best_route]['predicted_times'],
                    key=historical_data[best_route]['predicted_times'].get
                )
                best_pred = historical_data[best_route]['predicted_times'][best_time]
                msg += (f"Recommendation: Leave at {best_time} via {best_route} — "
                        f"predicted {best_pred:.1f} min.\n\n")
            else:
                user_current = {
                    r: collected.get((user_origin, user_destination, r), {}).get('travel_time')
                    for r in user_routes
                }
                available = {r: t for r, t in user_current.items() if t is not None}
                if available:
                    msg = ("Current travel times (not enough data for ML predictions yet):\n" +
                           '\n'.join(f"  {r}: {t:.1f} min" for r, t in available.items()) +
                           "\n\nKeep running — predictions improve as data accumulates.\n")
                else:
                    msg = "No data collected for your routes this run.\n"

            if weather_data:
                msg += f"Weather: {weather_data['condition']}, {weather_data['temperature']:.1f}°C"
                if weather_data['rain_mm'] > 0:
                    msg += f", rain {weather_data['rain_mm']:.1f} mm/hr"
                msg += "\n"
                if not weather_data['is_good_time']:
                    msg += "⚠️  Conditions may not be ideal for travel.\n"

            if user_rain_pop >= RAIN_FORECAST_THRESHOLD:
                msg += f"🌧  {int(user_rain_pop * 100)}% rain probability during your commute window.\n"

            if is_special:
                msg += f"\nNote: Public holiday in {CONFIG['state']} — traffic patterns may differ."

            # Best route distance for cost estimate
            best_route_key = (
                min(
                    [(r, collected.get((user_origin, user_destination, r), {}).get('travel_time', 9999))
                     for r in user_routes],
                    key=lambda x: x[1]
                )[0] if user_routes else None
            )
            best_drive_t   = collected.get(
                (user_origin, user_destination, best_route_key), {}
            ).get('travel_time') if best_route_key else None
            best_dist_km   = collected.get(
                (user_origin, user_destination, best_route_key), {}
            ).get('distance_km', 0) if best_route_key else 0

            personal = (
                build_personal_block(
                    user, best_drive_t, best_dist_km,
                    transit_time, weather_data, user_rain_pop
                ) if best_drive_t is not None else ""
            )

            if has_user_left_today(user['chat_id']):
                logging.info(
                    f"Skipping message for {user.get('name', user['chat_id'])} "
                    f"— user has already left today. Data collection continues."
                )
            else:
                send_message_to_user(user['chat_id'], msg + personal)

        return "Data collected and analysed successfully", 200

    except Exception as e:
        logging.error(f"Error during data collection: {str(e)}")
        return f"Error during data collection: {str(e)}", 500


# ── Local testing ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    collect_data(None)
