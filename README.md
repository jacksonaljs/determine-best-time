# Smart Commute Prediction System

A serverless ML-powered commute intelligence system deployed on Google Cloud Platform.
It predicts the optimal time and route for each colleague's home→office commute, compares driving vs. public transit, accounts for weather and public holidays, and pushes personalized notifications through the team's existing messaging channel — so nobody has to manually check maps every morning.

---

## Table of Contents

1. [How It Works](#how-it-works)
2. [Architecture](#architecture)
3. [Machine Learning Details](#machine-learning-details)
4. [Data Sources](#data-sources)
5. [Per-User Personalization](#per-user-personalization)
6. [GCP Setup Guide (step by step)](#gcp-setup-guide)
7. [Adding Users](#adding-users)
8. [Adding Routes for a User](#adding-routes-for-a-user)
9. [config.json Reference](#configjson-reference)
10. [Environment Variables](#environment-variables)
11. [Cost Information](#cost-information)
12. [Troubleshooting](#troubleshooting)

---

## How It Works

Every time the Cloud Function runs (triggered on a schedule):

```
┌─────────────────────────────────────────────────────────────────────────┐
│  Cloud Scheduler  ──►  Cloud Function (collect_data)                    │
│                                                                          │
│  1. Load config from GCS bucket (config.json)                           │
│  2. Fetch current weather + rain forecast  ←── OpenWeather API          │
│  3. Fetch transit time (bus/metro)         ←── Google Maps (transit)    │
│  4. For each route: fetch driving time     ←── Google Maps (driving)    │
│  5. Store all records in Firestore         ──► travel_times collection  │
│  6. Load historical records from Firestore ←── travel_times collection  │
│  7. Per user: train/load ML model, predict ←── GCS (model storage)     │
│  8. Build personalized message per user    ──► Telegram Bot API         │
└─────────────────────────────────────────────────────────────────────────┘
```

**What each user receives in their notification:**
- Current live travel time for their routes
- ML-predicted travel time for the next 3 departure hours
- Historical average ± standard deviation
- Model accuracy (MAE in minutes)
- Top 3 factors influencing today's prediction
- Driving vs. public transit comparison (time + cost)
- Vehicle-specific recommendation (car vs. bike — bike excluded if rain forecast)
- Weather conditions and Karnataka holiday notice

---

## Architecture

```
GCS Bucket
├── config.json              ← runtime config (routes, users, state, time windows)
└── models/
    ├── model_Route1.joblib  ← persisted ML model per route
    └── model_Route2.joblib

Firestore
└── travel_times/            ← time-series collection
    └── {doc_id}
        ├── timestamp
        ├── origin
        ├── destination
        ├── route
        ├── travel_time      (minutes)
        ├── distance_km
        ├── weather_condition
        ├── temperature
        ├── rain_mm          (mm/hr)
        ├── is_special_day
        └── transit_time     (minutes, nullable)

Cloud Function
└── collect_data(request)    ← HTTP trigger, called by Cloud Scheduler
```

**Why models are stored in GCS:**
Cloud Functions are stateless and ephemeral — local `/tmp` storage does not survive between invocations. If models were saved locally, the function would retrain from scratch on every cold start. By storing to GCS, the model persists across all invocations and accumulates learning over time.

**Smart daily retraining:**
The function checks the GCS blob's `updated` timestamp. If the model was already trained today (IST), it loads the existing model and skips retraining — reducing compute time and GCP costs for all subsequent runs that day. The model is only retrained once per day with all accumulated data.

---

## Machine Learning Details

### Model: Gradient Boosting Regressor

```python
GradientBoostingRegressor(
    n_estimators=200,   # 200 sequential trees
    learning_rate=0.05, # small steps to reduce overfitting
    max_depth=4,        # shallow trees for regularisation
    subsample=0.8,      # stochastic sampling — further reduces overfitting
    random_state=42
)
```

**Why Gradient Boosting over Random Forest:**
- Builds trees **sequentially**, each correcting the residual errors of the previous — leads to lower bias
- Better on structured tabular data where feature interactions matter (time + weather + weekday)
- `subsample=0.8` adds stochastic regularisation similar to Random Forest's bagging
- Has built-in `feature_importances_` for interpretability
- Typically 5-15% better MAE than Random Forest on commute-style time-series tabular data

### Features (8 total)

| Feature | Type | Description |
|---|---|---|
| `day_of_week` | int (0–6) | Monday=0 … Sunday=6 |
| `sin_time` | float | `sin(2π × hour / 24)` — circular encoding |
| `cos_time` | float | `cos(2π × hour / 24)` — circular encoding |
| `is_weekend` | binary | 1 if Saturday or Sunday |
| `weather_is_bad` | binary | 1 if Rain, Snow, or Thunderstorm |
| `rain_mm` | float | Actual rain volume in mm/hr (more granular than binary flag) |
| `temperature` | float | Ambient temperature in °C |
| `is_special_day` | binary | 1 if Karnataka public holiday |

**Why circular time encoding (sin/cos)?**
A naive hour feature (0–23) creates a false discontinuity: 23 and 0 appear far apart numerically but are actually 1 hour apart. Circular encoding maps hours onto a unit circle — so 23:00 and 00:00 are adjacent — which dramatically improves pattern recognition for time-of-day effects.

### Training Strategy

- **Data source:** All accumulated Firestore records for the specific (origin, destination, route) — no cutoff, the model grows smarter as data accumulates
- **Filtering:** Only records within the user's configured commute window are used for training
- **Split:** 80% training / 20% test (stratified by time, `random_state=42` for reproducibility)
- **Retraining:** Once per calendar day (IST) — the rest of the day's invocations load the saved model
- **Minimum records:** At least 5 records required before training; raw current data shown if fewer

### Predictions

For each run, the model predicts travel time for the **next 3 hours** from now that fall within the user's configured commute window. If the current time is already past today's window, it predicts for the start of tomorrow's window.

---

## Data Sources

| Source | What it provides | API endpoint |
|---|---|---|
| Google Maps Directions API | Driving travel time (with live traffic), route distance | `/maps/api/directions/json` |
| Google Maps Directions API | Transit (bus/metro) travel time | Same endpoint, `mode=transit` |
| OpenWeather Current Weather | Condition, temperature, rain volume (mm/hr) | `/data/2.5/weather` |
| OpenWeather 5-Day Forecast | Rain probability (`pop`) for commute window | `/data/2.5/forecast` |
| `holidays` Python library | Karnataka (or any Indian state) public holiday calendar | Local computation |

**Rain probability (`pop`):**
The forecast API returns rain probability in 3-hour slots for the next 5 days. The system scans all slots that overlap the user's commute window and takes the maximum — if any slot in the window has ≥50% rain probability, the bike recommendation is suppressed for that user.

---

## Per-User Personalization

Each user can have:
- Their own home lat/long (different from colleagues)
- Their own set of routes (home→office specific to their neighbourhood)
- Their own commute time window (e.g. one person leaves at 7:30 AM, another at 9:30 AM)
- Their own vehicle(s): `"car"`, `"bike"`, or both as a list `["car", "bike"]`

When a user has their own routes, the system trains a separate ML model for those routes using only their route history. Users sharing the same global routes share a model.

**Vehicle cost estimates:**

| Mode | Speed factor | Cost/km | Notes |
|---|---|---|---|
| Car | 1.0× (Maps baseline) | ₹8/km | Approximate city petrol car |
| Bike/Motorcycle | 0.85× (15% faster) | ₹3/km | Lane-splitting in Bangalore traffic |
| Public Transit | Maps transit time | ₹2/km | Blended BMTC bus + metro average |

The notification shows both the **fastest** and **cheapest** mode — they are often different — and lets the user decide.

---

## GCP Setup Guide

This guide assumes you have zero prior GCP experience. Follow each step in order.

### Step 1: Create a Google Account and GCP Project

1. Go to [https://console.cloud.google.com](https://console.cloud.google.com)
2. Sign in with your Google account
3. Click **"Select a project"** at the top → **"New Project"**
4. Give it a name (e.g. `smart-commute`) → click **"Create"**
5. Make sure this new project is selected in the top bar

### Step 2: Enable Billing

Cloud Functions require a billing account (but you won't be charged within free tier limits):

1. In the left menu, go to **Billing**
2. Click **"Link a billing account"** → add your card
3. You will not be charged unless you exceed the free tier (see [Cost Information](#cost-information))

### Step 3: Enable Required APIs

In the GCP Console search bar, search for each of these APIs and click **"Enable"**:

- **Cloud Functions API**
- **Cloud Build API** (required for deploying functions)
- **Cloud Scheduler API**
- **Cloud Firestore API**
- **Cloud Storage API**

Or run this in Google Cloud Shell (click the `>_` icon at the top right of the console):

```bash
gcloud services enable cloudfunctions.googleapis.com \
  cloudbuild.googleapis.com \
  cloudscheduler.googleapis.com \
  firestore.googleapis.com \
  storage.googleapis.com
```

### Step 4: Get Your API Keys

**Google Maps API Key:**
1. Go to [https://console.cloud.google.com/apis/credentials](https://console.cloud.google.com/apis/credentials)
2. Click **"+ Create Credentials"** → **"API Key"**
3. Copy the key — you'll need it later
4. Click **"Edit API key"** → restrict it to: Directions API only (for security)

Also enable the **Directions API**:
- Search for "Directions API" in the GCP console and click Enable

**OpenWeather API Key:**
1. Go to [https://openweathermap.org/api](https://openweathermap.org/api)
2. Sign up for a free account
3. Go to your profile → **"My API Keys"** → copy the default key
4. The free plan includes Current Weather and 5-Day Forecast — both needed here

### Step 5: Create a Telegram Bot

1. Open Telegram and search for **@BotFather**
2. Send `/newbot`
3. Give your bot a name (e.g. "Commute Bot") and a username (must end in `bot`, e.g. `my_commute_bot`)
4. BotFather will give you a **bot token** — save it

**Get your Chat ID:**
1. Start a chat with your bot (search for it in Telegram and press Start)
2. Open this URL in a browser (replace `YOUR_BOT_TOKEN` with your actual token):
   ```
   https://api.telegram.org/botYOUR_BOT_TOKEN/getUpdates
   ```
3. Send a message to the bot from Telegram, then refresh that URL
4. Look for `"chat": {"id": 123456789}` — that number is your chat ID
5. Repeat for each colleague who should receive notifications

### Step 6: Set Up Firestore

1. In the GCP Console, go to **Firestore** (search for it)
2. Click **"Create Database"**
3. Choose **"Native mode"** (not Datastore mode)
4. Choose a region close to your users (e.g. `asia-south1` for India)
5. Click **"Create"** — no further setup needed; collections are created automatically

### Step 7: Create a GCS Bucket

1. Go to **Cloud Storage** in the GCP Console
2. Click **"+ Create"**
3. Give it a name (e.g. `smart-commute-config-yourname` — must be globally unique)
4. Region: choose the same region as Firestore (e.g. `asia-south1`)
5. Leave all other settings as default → click **"Create"**
6. Save the bucket name — you'll need it as an environment variable

### Step 8: Upload config.json to GCS

First, create your `config.json` file (see [config.json Reference](#configjson-reference) below).

To upload:
1. In Cloud Storage, click on your bucket name
2. Click **"Upload files"** → upload your `config.json`

Or via Cloud Shell:
```bash
gsutil cp config.json gs://YOUR_BUCKET_NAME/config.json
```

### Step 9: Deploy the Cloud Function

Open Cloud Shell (the `>_` icon at top right of the GCP Console) and run:

```bash
# Clone or upload your code first
# Then deploy:
gcloud functions deploy collect_data \
  --runtime python311 \
  --trigger-http \
  --allow-unauthenticated \
  --region asia-south1 \
  --set-env-vars GOOGLE_MAPS_API_KEY=YOUR_MAPS_KEY,\
TELEGRAM_BOT_TOKEN=YOUR_BOT_TOKEN,\
TELEGRAM_CHAT_IDS=CHAT_ID_1,CHAT_ID_2,\
OPENWEATHER_API_KEY=YOUR_WEATHER_KEY,\
GCS_BUCKET_NAME=YOUR_BUCKET_NAME \
  --memory 512MB \
  --timeout 300s
```

**To upload your code to Cloud Shell:**
1. Click the three-dot menu (⋮) in Cloud Shell → **"Upload"**
2. Upload `main.py` and `requirements.txt`

**requirements.txt** (create this file alongside main.py):
```
google-cloud-storage
google-cloud-firestore
firebase-admin
requests
pytz
numpy
pandas
scikit-learn
holidays
joblib
```

After deployment, GCP will give you a **trigger URL** — save it.

### Step 10: Set Up Cloud Scheduler (automatic daily trigger)

1. Go to **Cloud Scheduler** in the GCP Console
2. Click **"+ Create Job"**
3. Fill in:
   - **Name:** `commute-data-collector`
   - **Region:** same as your function
   - **Frequency:** `0 7-22 * * 1-5` (every hour from 7 AM to 10 PM, weekdays only)
     - Or `*/30 7 * * 1-5` for every 30 minutes during the 7 AM hour only
   - **Timezone:** `Asia/Kolkata`
   - **Target:** HTTP
   - **URL:** paste your Cloud Function trigger URL
   - **HTTP Method:** GET
4. Click **"Create"**

**Cron expression examples:**
```
0 7 * * 1-5          → 7:00 AM every weekday
*/15 7-10 * * 1-5    → every 15 minutes from 7 AM to 10 AM, weekdays
0 7,8,9 * * 1-5      → exactly 7 AM, 8 AM, and 9 AM, weekdays
```

### Step 11: Test the Function

1. Go to **Cloud Functions** → click your function name → **"Testing"** tab
2. Click **"Test the function"** — you should see "Data collected and analysed successfully"
3. Check your Telegram — you should receive a message
4. Check Firestore → `travel_times` collection — you should see a new document

---

## Adding Users

Edit `config.json` in your GCS bucket and add each person to the `"users"` array.

**Minimal entry** (uses global routes and commute window):
```json
{
  "chat_id": "123456789",
  "name": "Priya",
  "vehicle": "car"
}
```

**Full entry** (custom home location, routes, and commute window):
```json
{
  "chat_id": "987654321",
  "name": "Rahul",
  "vehicle": ["car", "bike"],
  "commute_window": {"start": "09:00", "end": "11:00"},
  "origin": "12.9352, 77.6245",
  "destination": "12.9716, 77.5946",
  "routes": [
    {
      "route_name": "Rahul Route A",
      "waypoints": "via:12.9450,77.6100|via:12.9580,77.6000"
    },
    {
      "route_name": "Rahul Route B",
      "waypoints": "via:12.9480,77.6200"
    }
  ]
}
```

**How to find your Chat ID:**
Send a message to your Telegram bot, then open:
```
https://api.telegram.org/botYOUR_BOT_TOKEN/getUpdates
```
Look for `"chat": {"id": YOUR_CHAT_ID}`.

After editing `config.json`, re-upload it to GCS — the function reads it fresh on every run, so no redeployment needed.

---

## Adding Routes for a User

Routes are defined as a list of waypoints between the origin and destination.

**Step 1: Find your home coordinates (origin)**
1. Open Google Maps on desktop
2. Right-click on your home location → click the coordinates shown at the top of the menu
3. They are copied in `latitude, longitude` format (e.g. `12.9352, 77.6245`)

**Step 2: Find your office coordinates (destination)**
Same as above — right-click on your office location.

**Step 3: Define waypoints for each route**
A route is a sequence of intermediate lat/lon points that guide the path:
1. Open Google Maps and plan a route from home to office
2. Drag the route line to pass through the roads you normally use
3. Note intermediate intersection or landmark coordinates along the way
4. Format: `"via:LAT1,LON1|via:LAT2,LON2|via:LAT3,LON3"`

**Step 4: Add to config.json under your user entry** (see example above)

**Step 5: Upload the updated config.json to GCS**

The system will start collecting data for your routes immediately on the next function run. ML predictions will start appearing once at least 5 records have been collected.

---

## config.json Reference

Full example with all supported fields:

```json
{
  "state": "KA",
  "origin": "12.9155, 77.6366",
  "destination": "12.8998, 77.6445",
  "time_window": {
    "start": "07:00",
    "end": "22:00"
  },
  "routes": [
    {
      "route_name": "Main Route",
      "waypoints": "via:12.9100,77.6300|via:12.9050,77.6380"
    },
    {
      "route_name": "Alternate Route",
      "waypoints": "via:12.9080,77.6420"
    }
  ],
  "users": [
    {
      "chat_id": "123456789",
      "name": "Jackson",
      "vehicle": ["car", "bike"],
      "commute_window": {"start": "08:30", "end": "10:30"}
    },
    {
      "chat_id": "987654321",
      "name": "Priya",
      "vehicle": "car",
      "commute_window": {"start": "09:00", "end": "11:00"},
      "origin": "12.9400, 77.6100",
      "destination": "12.8998, 77.6445",
      "routes": [
        {
          "route_name": "Priya Route 1",
          "waypoints": "via:12.9300,77.6200|via:12.9200,77.6300"
        }
      ]
    }
  ]
}
```

| Field | Required | Description |
|---|---|---|
| `state` | Yes | Indian state code for holiday calendar (e.g. `"KA"` for Karnataka) |
| `origin` | Yes | Global default origin as `"lat, lon"` |
| `destination` | Yes | Global default destination as `"lat, lon"` |
| `time_window` | Yes | Global data collection window (used for users without `commute_window`) |
| `routes` | Yes | Global route list (used for users without their own `routes`) |
| `users` | Recommended | List of user configs. Falls back to `TELEGRAM_CHAT_IDS` env var if omitted |
| `users[].chat_id` | Yes | Telegram chat ID of the user |
| `users[].name` | No | Display name in notification greeting |
| `users[].vehicle` | No | `"car"`, `"bike"`, or `["car","bike"]`. Default: `"car"` |
| `users[].commute_window` | No | Override time window for this user's predictions |
| `users[].origin` | No | Override origin for this user (their home coordinates) |
| `users[].destination` | No | Override destination (typically same office for all) |
| `users[].routes` | No | Override routes for this user |

---

## Environment Variables

Set these when deploying the Cloud Function:

| Variable | Description |
|---|---|
| `GOOGLE_MAPS_API_KEY` | Google Maps Directions API key |
| `TELEGRAM_BOT_TOKEN` | Telegram bot token from @BotFather |
| `TELEGRAM_CHAT_IDS` | Comma-separated chat IDs (fallback if no `users` in config) |
| `OPENWEATHER_API_KEY` | OpenWeatherMap API key (free tier) |
| `GCS_BUCKET_NAME` | Name of your GCS bucket (stores config.json and ML models) |

---

## Cost Information

This system was designed to operate within GCP's free tier and remained at **₹0/month for the first 7–8 months** before very modest charges began as Firestore data accumulated.

**GCP Free Tier limits (as of 2024):**

| Service | Free tier | Typical usage (15-min schedule, weekdays) |
|---|---|---|
| Cloud Functions | 2M invocations/month, 400K GB-seconds | ~3,000 invocations/month ✅ |
| Firestore | 1 GiB storage, 20K writes/day, 50K reads/day | ~100 writes/day ✅ |
| Cloud Storage | 5 GB storage | <10 MB (config + models) ✅ |
| Cloud Scheduler | 3 jobs free | 1 job used ✅ |

**After free tier:**
Once Firestore exceeds 1 GiB (typically after many months of data), costs are approximately ₹10–15/month at Indian pricing. Cloud Function compute cost remains negligible.

**Tips to stay within free tier:**
- Schedule less frequently (hourly instead of every 15 minutes)
- Set `time_window` to only your actual commute hours (e.g. `07:00` to `10:00`)
- The system automatically skips model retraining after the first daily run — reducing compute

---

## Troubleshooting

**No Telegram message received:**
- Verify the bot token is correct: `https://api.telegram.org/botYOUR_TOKEN/getMe`
- Verify your chat ID: send a message to the bot, then check `/getUpdates`
- Check Cloud Function logs: GCP Console → Cloud Functions → your function → **Logs**

**"Missing required environment variables" error:**
- All 5 environment variables must be set (see above)
- In GCP Console: Cloud Functions → your function → **Edit** → **Environment variables**

**Google Maps API error:**
- Ensure the **Directions API** is enabled in your GCP project
- Ensure your API key is not restricted to a different API

**No ML predictions (only current times shown):**
- Normal for the first few days — need at least 5 records per route
- Check Firestore: `travel_times` collection should be growing with each run

**Model not improving / same predictions every run:**
- Check GCS bucket: `models/` prefix should have `.joblib` files
- If files exist but predictions look wrong, try deleting them from GCS — the function will retrain from scratch

**Cloud Function timeout:**
- Increase timeout: `--timeout 300s` in the deploy command (max 540s)
- If you have many user-specific routes, consider splitting into multiple functions

**"ZERO_RESULTS" from Google Maps:**
- Your waypoints may be on roads with no route — simplify them
- Try removing waypoints one at a time to find the problem coordinate

---

## Multiple Routes Per User (and Why They Matter)

Between any two points (home and office), there are usually several physically distinct routes. Traffic on each route peaks at different times — one road might be congested at 8 AM but clear at 9 AM, while a parallel route behaves the opposite way. The system tracks all routes you define and the ML model learns the traffic pattern of **each route independently** — so the recommendation isn't just "when to leave" but "which road to take AND when."

**How to define multiple routes:**

1. Open Google Maps on desktop and route from your home to your office
2. Drag the blue route line to different roads to get alternate paths
3. For each route, note 1–3 intermediate waypoints (lat/lon coordinates of key turns or junctions along that path)
4. Add each as a separate entry in your `routes` list in `config.json`

```json
"routes": [
  {
    "route_name": "Via Outer Ring Road",
    "waypoints": "via:12.9350,77.6180|via:12.9200,77.6300"
  },
  {
    "route_name": "Via Sarjapur Road",
    "waypoints": "via:12.9150,77.6420|via:12.9050,77.6380"
  },
  {
    "route_name": "Via Koramangala",
    "waypoints": "via:12.9280,77.6240"
  }
]
```

Each route gets its own separate ML model trained on its own traffic history. The system compares predicted travel times across all routes for each upcoming departure hour and surfaces the best combination of route + departure time. If one route is consistently better at 8 AM but another wins at 9 AM, the model learns and reflects that.

**You only need to define the routes once** — after that, the system automatically collects data on all of them on every run. No manual map-checking required day to day.

---

## Route Similarity Warm-Start (Changing Home Address)

If a user moves house and enters a new lat/lon, their new routes start with zero history and ML predictions aren't available until enough records accumulate. The system handles this automatically through **proximity-based warm-starting**:

**How it works:**
1. Every time the function runs, it upserts a `route_index` collection in Firestore mapping each known (origin, destination) pair to its route names
2. When loading records for a new (origin, destination) pair with fewer than 5 records, the system checks the index for any existing pair whose **origin is within `route_similarity_km`** of the new origin **and** whose **destination is within the same threshold**
3. If a match is found, those historical records are included as **seed data** for training the new model
4. A user who moved 3 km away (but still takes the same highway for 80% of the journey) gets meaningful predictions from day one rather than waiting weeks

**Configuration — add to `config.json`:**
```json
"route_similarity_km": 5
```
Default is 5 km. Reduce to 2–3 km in dense urban areas for tighter matching.

**Firestore collections added automatically:**
```
route_index/
  {origin_dest_key}/
    origin, destination, routes[], updated_at
```

No additional setup required — the index is maintained automatically on every run.

---

## Local Testing

To test locally without GCP (requires environment variables set):

```bash
export GOOGLE_MAPS_API_KEY=your_key
export TELEGRAM_BOT_TOKEN=your_token
export TELEGRAM_CHAT_IDS=your_chat_id
export OPENWEATHER_API_KEY=your_key
export GCS_BUCKET_NAME=your_bucket

python3 main.py
```

Note: local testing still requires GCP credentials for Firestore and GCS access. Set up application default credentials:
```bash
gcloud auth application-default login
```
