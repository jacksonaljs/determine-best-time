# Smart Commute Prediction System

A serverless ML-powered commute intelligence system deployed on Google Cloud Platform.
Every 15 minutes during your configured commute window, it fetches live traffic, weather, and transit data, runs ML against your historical commute records, and pushes a personalized Telegram notification telling you which route to take and when to leave — so nobody has to manually check maps each morning.

---

## Table of Contents

1. [How It Works](#how-it-works)
2. [Architecture](#architecture)
3. [Machine Learning Details](#machine-learning-details)
4. [Data Sources](#data-sources)
5. [Per-User Personalization](#per-user-personalization)
6. [GCP Setup Guide (step by step)](#gcp-setup-guide)
7. [Telegram Bot Setup (detailed)](#telegram-bot-setup)
8. [The "Left" Command](#the-left-command)
9. [Adding Users](#adding-users)
10. [Adding Routes for a User](#adding-routes-for-a-user)
11. [Multiple Routes Per User (and Why They Matter)](#multiple-routes-per-user-and-why-they-matter)
12. [Route Similarity Warm-Start (Changing Home Address)](#route-similarity-warm-start-changing-home-address)
13. [config.json Reference](#configjson-reference)
14. [Environment Variables](#environment-variables)
15. [Cost Information](#cost-information)
16. [Troubleshooting](#troubleshooting)
17. [Local Testing](#local-testing)

---

## How It Works

Cloud Scheduler fires the function every 15 minutes during your configured commute window (e.g. every 15 minutes from 7:00 AM to 9:00 AM). Each trigger does a full fresh cycle:

```
Cloud Scheduler (every 15 min, e.g. */15 7-9 * * 1-5)
        |
        v
Cloud Function (collect_data) -- GET request
        |
        |-- 1. Load config from GCS (routes, users, time windows)
        |-- 2. Fetch current weather + rain forecast  <-- OpenWeather API
        |-- 3. Fetch current transit time (bus/metro)  <-- Google Maps (transit)
        |-- 4. For each route: fetch live driving time  <-- Google Maps (driving)
        |-- 5. Store all records in Firestore           --> travel_times collection
        |-- 6. Load full historical records from Firestore
        |-- 7. Run ML per route (load or retrain model) <-- GCS (model storage)
        `-- 8. For each user: build personalized message --> Telegram Bot API
                   (skipped if user sent "left" today)

Telegram Bot -- POST request (when user sends a message)
        |
        `-- collect_data handles "left" / "/left" command
                   -> marks user in Firestore
                   -> suppresses further messages for the day
                   -> data collection continues unaffected
```

**What each 15-minute notification contains:**
- Current live travel time for each of your routes right now
- ML-predicted travel times for the remaining slots in your window
- Historical average +/- standard deviation (so you know if today is unusual)
- Model accuracy (MAE in minutes)
- Top 3 factors influencing today's prediction
- Driving vs. public transit comparison (time + estimated cost)
- Vehicle recommendation (car vs. bike — bike excluded if rain is forecast)
- Weather conditions and Karnataka holiday notice if applicable
- A single best recommendation: which route, which departure time

**Example flow for a 7 AM to 9 AM window:**
- 7:00 -> notification sent (predicts best slots remaining in window)
- 7:15 -> fresh notification with updated live traffic
- 7:30 -> fresh notification
- ... continues every 15 min
- User sends "left" at 7:42 -> no more messages today; data collection continues silently
- 9:00 -> last scheduled check (data stored, no message sent to user who already left)

---

## Architecture

```
GCS Bucket
├── config.json              <- runtime config (routes, users, time windows)
└── models/
    ├── model_Route1.joblib  <- persisted ML model per route
    └── model_Route2.joblib

Firestore
├── travel_times/            <- time-series collection (one doc per route per run)
│   └── {doc_id}
│       ├── timestamp, origin, destination, route
│       ├── travel_time (minutes), distance_km
│       ├── weather_condition, temperature, rain_mm
│       ├── is_special_day, transit_time
├── route_index/             <- maps (origin, destination) to route names (warm-start)
└── user_status/             <- tracks "left" flag per user per day
    └── {chat_id}_{date}
        └── left: true/false, left_at

Cloud Function (HTTP trigger)
├── GET  -> scheduled data collection + ML + notifications
└── POST -> Telegram webhook (handles "left" command)
```

**Why models are stored in GCS:**
Cloud Functions are stateless and ephemeral — local `/tmp` storage does not survive between invocations. By storing models in GCS, they persist across all invocations and accumulate learning over time.

**Smart daily retraining:**
The function checks the GCS blob's `updated` timestamp. If the model was already retrained today (IST), subsequent runs load the existing model and skip retraining — saving compute cost for all the 15-minute runs after the first one each day.

---

## Machine Learning Details

### Model: Gradient Boosting Regressor

```python
GradientBoostingRegressor(
    n_estimators=200,   # 200 sequential trees
    learning_rate=0.05, # small steps to reduce overfitting
    max_depth=4,        # shallow trees for regularisation
    subsample=0.8,      # stochastic sampling -- further reduces overfitting
    random_state=42
)
```

**Why Gradient Boosting:**
- Builds trees sequentially, each correcting residual errors of the prior
- Better on structured tabular data where feature interactions matter (time + weather + weekday)
- `subsample=0.8` adds stochastic regularisation
- Has built-in `feature_importances_` — shows which factors matter most today

### Features (8 total)

| Feature | Type | Description |
|---|---|---|
| `day_of_week` | int (0-6) | Monday=0 ... Sunday=6 |
| `sin_time` | float | sin(2*pi * hour / 24) — circular encoding |
| `cos_time` | float | cos(2*pi * hour / 24) — circular encoding |
| `is_weekend` | binary | 1 if Saturday or Sunday |
| `weather_is_bad` | binary | 1 if Rain, Snow, or Thunderstorm |
| `rain_mm` | float | Actual rain volume in mm/hr (more granular than binary flag) |
| `temperature` | float | Ambient temperature in °C |
| `is_special_day` | binary | 1 if Karnataka public holiday |

**Why circular time encoding (sin/cos)?**
A naive hour feature (0-23) creates a false discontinuity: 23 and 0 appear far apart numerically but are only 1 hour apart. Circular encoding maps hours onto a unit circle so the model sees them as adjacent.

### Training Strategy

- **Data:** All accumulated Firestore records for the specific (origin, destination, route) — grows smarter as more data accumulates
- **Split:** 80% training / 20% test
- **Retraining:** Once per calendar day (IST) — all other 15-minute runs that day load the saved model
- **Minimum records:** At least 5 records required before ML predictions appear; raw current times shown until then

### Predictions

Each 15-minute run predicts travel times for the **next few upcoming departure slots** within the user's commute window. The best combination of route + departure slot is surfaced as the recommendation. As the window progresses, the prediction window narrows — by 8:45 in a 7-9 AM window, it shows only the remaining slots.

---

## Data Sources

| Source | What it provides | API |
|---|---|---|
| Google Maps Directions API | Driving time (live traffic + best_guess model), distance | `/maps/api/directions/json` |
| Google Maps Directions API | Transit time (bus/metro) | Same endpoint, `mode=transit` |
| OpenWeather Current Weather | Condition, temperature, rain volume (mm/hr) | `/data/2.5/weather` |
| OpenWeather 5-Day Forecast | Rain probability (`pop`) for commute window | `/data/2.5/forecast` |
| `holidays` Python library | Karnataka (or any Indian state) public holiday calendar | Local |

---

## Per-User Personalization

Each user can have:
- Their own home lat/long (different from colleagues)
- Their own set of routes (home to office specific to their neighbourhood)
- Their own commute time window (e.g. one person's window is 7-9 AM, another's is 9-11 AM)
- Their own vehicle(s): `"car"`, `"bike"`, or both as a list `["car", "bike"]`

When a user has their own routes, a separate ML model is trained on their route history only.

**Vehicle cost estimates:**

| Mode | Speed factor | Cost/km | Notes |
|---|---|---|---|
| Car | 1.0x (Maps baseline) | Rs.8/km | Approximate city petrol car |
| Bike/Motorcycle | 0.85x (15% faster) | Rs.3/km | Lane-splitting in Bangalore traffic |
| Public Transit | Maps transit time | Rs.2/km | Blended BMTC bus + metro average |

The notification shows both the **fastest** and **cheapest** mode — they are often different.

---

## GCP Setup Guide

This guide assumes zero prior GCP experience. Follow each step in order.

### Step 1: Create a Google Account and GCP Project

1. Go to https://console.cloud.google.com
2. Sign in with your Google account
3. Click **"Select a project"** at the top → **"New Project"**
4. Give it a name (e.g. `smart-commute`) → click **"Create"**
5. Make sure this new project is selected in the top bar

### Step 2: Enable Billing

Cloud Functions require a billing account (but you will not be charged within free tier limits):

1. In the left menu, go to **Billing**
2. Click **"Link a billing account"** → add your card
3. You will not be charged unless you exceed the free tier (see [Cost Information](#cost-information))

### Step 3: Enable Required APIs

In the GCP Console search bar, search for each of these and click **"Enable"**:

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
1. Go to https://console.cloud.google.com/apis/credentials
2. Click **"+ Create Credentials"** → **"API Key"** → copy the key
3. Also enable the **Directions API**: search for it in the GCP console and click Enable
4. Optional: click "Edit API key" → restrict it to Directions API only for security

**OpenWeather API Key:**
1. Go to https://openweathermap.org/api → sign up for a free account
2. Go to your profile → **"My API Keys"** → copy the default key
3. The free plan includes Current Weather and 5-Day Forecast — both are used here

### Step 5: Set Up Firestore

1. In the GCP Console, search for **Firestore** → click it
2. Click **"Create Database"**
3. Choose **"Native mode"** (not Datastore mode)
4. Choose a region close to your users (e.g. `asia-south1` for India)
5. Click **"Create"** — collections are created automatically when the function first runs

### Step 6: Create a GCS Bucket

1. Go to **Cloud Storage** → click **"+ Create"**
2. Give it a globally unique name (e.g. `smart-commute-yourname`)
3. Region: same as Firestore (e.g. `asia-south1`)
4. Leave all other settings default → click **"Create"**
5. Save the bucket name — you will need it as an environment variable

### Step 7: Upload config.json to GCS

Create your `config.json` (see [config.json Reference](#configjson-reference)) and upload it:

1. In Cloud Storage, click on your bucket → **"Upload files"** → upload `config.json`

Or via Cloud Shell:
```bash
gsutil cp config.json gs://YOUR_BUCKET_NAME/config.json
```

### Step 8: Deploy the Cloud Function

Open Cloud Shell (the `>_` icon at top right) and run:

```bash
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
1. Click the three-dot menu in Cloud Shell → **"Upload"**
2. Upload `main.py` and `requirements.txt`

**requirements.txt:**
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

After deployment, GCP gives you a **trigger URL** — save it. It looks like:
`https://REGION-PROJECT_ID.cloudfunctions.net/collect_data`

### Step 9: Set Up Cloud Scheduler (15-minute trigger)

1. Go to **Cloud Scheduler** → **"+ Create Job"**
2. Fill in:
   - **Name:** `commute-data-collector`
   - **Region:** same as your function
   - **Frequency:** `*/15 7-9 * * 1-5` (every 15 minutes from 7:00 to 9:45, weekdays only)
     - Adjust the hours to match your commute window
   - **Timezone:** `Asia/Kolkata`
   - **Target:** HTTP
   - **URL:** paste your Cloud Function trigger URL from Step 8
   - **HTTP Method:** GET
3. Click **"Create"**

**Cron expression examples:**
```
*/15 7-9 * * 1-5     -> every 15 min from 7:00 to 9:45 AM, weekdays (recommended)
*/15 8-10 * * 1-5    -> every 15 min from 8:00 to 10:45 AM, weekdays
*/30 7-9 * * 1-5     -> every 30 min from 7:00 to 9:30 AM, weekdays
0 7,8,9 * * 1-5      -> exactly 7:00, 8:00, 9:00 AM only
```

If different users have different commute windows, set the scheduler to cover the widest window across all users (e.g. if one person is 7-9 AM and another is 9-11 AM, use `*/15 7-11 * * 1-5`). The system handles per-user windows individually.

### Step 10: Test the Function

1. Go to **Cloud Functions** → click your function → **"Testing"** tab
2. Click **"Test the function"** — you should see "Data collected and analysed successfully"
3. Check your Telegram — you should receive a message
4. Check Firestore → `travel_times` collection — a new document should appear

---

## Telegram Bot Setup

This section covers everything you need to know about Telegram bots — from creating one to receiving replies from users.

### Creating a Bot

1. Open Telegram and search for **@BotFather**
2. Send the message: `/newbot`
3. BotFather asks for a display name — type anything (e.g. "Commute Bot")
4. BotFather asks for a username — must end in `bot` (e.g. `my_commute_bot`)
5. BotFather replies with your **bot token** — save it immediately. It looks like:
   `1234567890:ABCdefGhIJKlmNOpqRsTUVwxYZ`

> Keep your bot token secret. Anyone with it can control your bot and read messages sent to it.

### Getting Personal Chat IDs

The bot sends messages directly to individuals. To get someone's personal chat ID:

1. The person must **open Telegram and send any message to your bot first** (e.g. "hi"). This step is mandatory — a bot cannot message someone who has never contacted it. Have each colleague do this once.
2. Open this URL in your browser (replace with your actual token):
   ```
   https://api.telegram.org/botYOUR_BOT_TOKEN/getUpdates
   ```
3. If you see `"result":[]`, have the person send another message to the bot and refresh the page
4. Look for `"chat": {"id": 123456789}` — that positive number is their personal chat ID
5. Repeat for each person who should receive notifications

> **Important:** The bot can only send messages to someone who has previously contacted it at least once. It cannot initiate contact with strangers. If someone blocks and unblocks the bot, they need to message it again.

### Getting Group Chat IDs

If your team uses a Telegram group and you want the bot to post there instead of personal chats:

1. Add the bot to the group: open the group → tap the group name → Add Members → search for your bot username → Add
2. Send any message in the group
3. Open `https://api.telegram.org/botYOUR_BOT_TOKEN/getUpdates`
4. Look for `"chat": {"id": -100XXXXXXXXXX, "type": "group"}` or `"supergroup"` — the ID is a **negative** number
5. Use this negative number as the `chat_id` in your config

> Group chat IDs are negative numbers (e.g. `-1001234567890`). Personal chat IDs are always positive.

### Personal Messages vs Group Messages

| | Personal chat | Group chat |
|---|---|---|
| Person must message bot first? | Yes | No (just add the bot) |
| Chat ID format | Positive number | Negative number |
| Each person gets their own message? | Yes, personalized | No, one shared message for the group |
| "Left" command works? | Yes, directly | User must DM the bot separately |
| Bot receives group messages? | N/A | Only if added as admin or specifically mentioned |

**Recommendation:** Use personal chats for fully personalized notifications (separate prediction per person). Use a group chat for a simpler setup where one shared update is enough for everyone.

### Why Private Channels Will Not Work

Telegram **channels** are broadcast-only — members cannot send messages back, which means the "left" command cannot work in a channel. Channels also require the bot to be an admin with specific permissions. Use a **group** or **personal chats** instead.

### Tagging a User in a Group Message

If the bot posts to a group and you want it to mention a specific person (so they get a notification even if they muted the group), the bot can include their username in the message:

Add `"telegram_username"` to their entry in config.json:
```json
{
  "chat_id": "-1001234567890",
  "name": "Priya",
  "telegram_username": "priya_sharma",
  "vehicle": "car"
}
```

The bot will include `@priya_sharma` in the message — Telegram highlights this and sends a notification to the tagged user regardless of group notification settings.

> Tagging only works if the person has a public username set in Telegram (Settings → Username). If they have no username, omit this field.

### Setting Up the Webhook (Required for "Left" Command)

For the bot to **receive** messages from users (not just send them), you must register your Cloud Function URL as a Telegram webhook. This is a one-time setup done after Step 8.

**Run this command once — replace the placeholders:**

```bash
curl -X POST "https://api.telegram.org/botYOUR_BOT_TOKEN/setWebhook" \
  -H "Content-Type: application/json" \
  -d '{"url": "https://YOUR_FUNCTION_URL"}'
```

Or paste this URL directly in your browser:
```
https://api.telegram.org/botYOUR_BOT_TOKEN/setWebhook?url=https://YOUR_FUNCTION_URL
```

**Verify the webhook is active:**
```
https://api.telegram.org/botYOUR_BOT_TOKEN/getWebhookInfo
```
You should see `"url": "your-function-url"` and `"pending_update_count": 0`.

**How it works after setup:**
- Whenever anyone messages the bot, Telegram immediately calls your Cloud Function with a POST request containing the message
- The function reads the message text and checks if it is "left" or "/left"
- Cloud Scheduler's GET requests are unaffected — the function checks `request.method` to tell them apart

**To remove the webhook** (if you ever want to go back to manual polling):
```
https://api.telegram.org/botYOUR_BOT_TOKEN/deleteWebhook
```

---

## The "Left" Command

Once a user has left for the office, they do not need any more commute updates for the day. The "left" command tells the bot to stop sending them messages without interrupting data collection.

### How to Use It

Open a direct chat with the bot in Telegram and send:
```
left
```
or:
```
/left
```

The bot replies: *"Got it! I won't send you any more updates today. Data collection continues in the background so the model keeps learning. Safe travels!"*

### What Happens in the Background

1. Telegram sends the message to your Cloud Function via the webhook (POST request)
2. The function writes `left: true` to Firestore under `user_status/{chat_id}_{today_date}`
3. For every 15-minute run for the rest of the day, before sending a message the function checks this flag
4. If the flag is set, the function still:
   - Fetches live Maps and weather data (stored in Firestore — model keeps learning)
   - Trains/loads the ML model
   - Builds the message
   - **Skips sending the message** (user is not disturbed)
5. The flag **resets automatically at midnight IST** — the Firestore key includes the date, so tomorrow's first run sees no flag and resumes sending normally

### Important Notes About the "Left" Command

- The person must send "left" as a **direct message to the bot**, not in a group chat
- To find the bot: tap the search icon in Telegram → type the bot's username (e.g. `@my_commute_bot`) → open the chat
- Message suppression is **per-user, per-day** — one person stopping their messages has zero effect on anyone else's notifications
- There is no "resume" command needed — messages automatically resume the next morning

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

**Full entry** (custom home location, routes, commute window):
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

After editing `config.json`, re-upload it to GCS — the function reads it fresh on every run, so no redeployment needed.

---

## Adding Routes for a User

**Step 1: Find your home coordinates (origin)**
1. Open Google Maps on desktop
2. Right-click your home location → click the coordinates shown at the top of the context menu
3. They copy in `latitude, longitude` format (e.g. `12.9352, 77.6245`)

**Step 2: Find your office coordinates (destination)**
Same process — right-click your office location.

**Step 3: Define waypoints for each route**
1. Plan a route from home to office on Google Maps
2. Drag the blue route line to pass through the roads you normally use
3. Note 1-3 intermediate intersection or landmark coordinates along the way
4. Format: `"via:LAT1,LON1|via:LAT2,LON2"`

**Step 4: Add to config.json and upload to GCS**

ML predictions appear once at least 5 records are collected for a route (typically within the first day or two of running).

---

## Multiple Routes Per User (and Why They Matter)

Between any two points there are usually several distinct roads. Traffic on each peaks at different times — one road might be worst at 8 AM and clear at 9 AM, while a parallel route behaves the opposite way. The system tracks each route independently and the ML model learns the traffic pattern of each route separately — so the recommendation is not just "when to leave" but "which road to take AND when."

**You only need to define the routes once** — the system then collects data on all of them every 15 minutes automatically.

**Example:**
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

Each route gets its own ML model trained on its own traffic history. The system compares predicted travel times across all routes for each upcoming departure slot and surfaces the best combination.

---

## Route Similarity Warm-Start (Changing Home Address)

If a user moves house and enters a new lat/lon, their new routes start with zero history. The system handles this automatically:

1. Every run upserts a `route_index` collection in Firestore mapping each known (origin, destination) pair to its route names
2. When loading records for a new pair with fewer than 5 records, the system checks for existing pairs whose origin and destination are both within `route_similarity_km` (default 5 km) of the new location
3. If found, those historical records are included as seed data for training the new model
4. A user who moved 3 km away but still takes the same highway for most of the journey gets useful predictions from the first day rather than waiting weeks

**Configuration in config.json:**
```json
"route_similarity_km": 5
```
Default is 5 km. Reduce to 2-3 km in dense urban areas for tighter matching.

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
    "end": "09:00"
  },
  "route_similarity_km": 5,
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
| `state` | Yes | Indian state code for holidays (e.g. `"KA"` for Karnataka) |
| `origin` | Yes | Global default origin as `"lat, lon"` |
| `destination` | Yes | Global default destination |
| `time_window` | Yes | Global data collection window — used for users without `commute_window` |
| `routes` | Yes | Global route list — used for users without their own `routes` |
| `route_similarity_km` | No | Proximity threshold for warm-start (default 5 km) |
| `users` | Recommended | List of user configs. Falls back to `TELEGRAM_CHAT_IDS` env var if omitted |
| `users[].chat_id` | Yes | Telegram chat ID (personal = positive number, group = negative number) |
| `users[].name` | No | Display name in notification |
| `users[].vehicle` | No | `"car"`, `"bike"`, or `["car","bike"]`. Default: `"car"` |
| `users[].commute_window` | No | Override time window for this user's predictions and message scheduling |
| `users[].origin` | No | Override origin (their home lat/lon) |
| `users[].destination` | No | Override destination |
| `users[].routes` | No | Override routes for this user |

---

## Environment Variables

**Never hardcode API keys or tokens in your code files.** All secrets are read from environment variables at runtime. There are two ways to set them:

### Option A: Set Directly on the Cloud Function (simpler)

Pass them in the deploy command (Step 8):
```bash
--set-env-vars GOOGLE_MAPS_API_KEY=YOUR_KEY,TELEGRAM_BOT_TOKEN=YOUR_TOKEN,...
```

Or update them after deployment without redeploying:
1. GCP Console → Cloud Functions → your function → **Edit**
2. Scroll to **Environment variables** → add or update each variable
3. Click **Deploy** to apply changes

### Option B: Use GCP Secret Manager (more secure)

Secret Manager stores secrets encrypted and lets you rotate them without touching code.

1. Go to **Secret Manager** in GCP Console → **"+ Create Secret"**
2. Name it (e.g. `telegram-bot-token`) → paste the value → **"Create"**
3. Repeat for each secret
4. Grant your Cloud Function's service account access:
   - Secret Manager → click your secret → **Permissions** tab
   - Add the service account (looks like `PROJECT_ID@appspot.gserviceaccount.com`)
   - Role: **Secret Manager Secret Accessor**
5. Reference secrets in the deploy command:
   ```bash
   --set-secrets TELEGRAM_BOT_TOKEN=telegram-bot-token:latest,\
   GOOGLE_MAPS_API_KEY=google-maps-key:latest
   ```

The code reads them the same way either way — `os.environ.get('TELEGRAM_BOT_TOKEN')` works for both options.

### Variable Reference

| Variable | Description |
|---|---|
| `GOOGLE_MAPS_API_KEY` | Google Maps Directions API key |
| `TELEGRAM_BOT_TOKEN` | Telegram bot token from @BotFather |
| `TELEGRAM_CHAT_IDS` | Comma-separated chat IDs (fallback if no `users` in config) |
| `OPENWEATHER_API_KEY` | OpenWeatherMap API key (free tier) |
| `GCS_BUCKET_NAME` | Name of your GCS bucket |

### For Local Testing

Create a file named `.env` in the project folder (already gitignored — it will never be committed):
```
GOOGLE_MAPS_API_KEY=your_key_here
TELEGRAM_BOT_TOKEN=your_token_here
TELEGRAM_CHAT_IDS=your_chat_id_here
OPENWEATHER_API_KEY=your_key_here
GCS_BUCKET_NAME=your_bucket_here
```

Load it before running:
```bash
export $(cat .env | xargs)
python3 main.py
```

---

## Cost Information

This system was designed to run within GCP's free tier and remained at zero cost for the first 7-8 months before very modest charges began as Firestore data accumulated.

**GCP Free Tier (approximate):**

| Service | Free tier | Typical usage (15-min schedule, weekdays) |
|---|---|---|
| Cloud Functions | 2M invocations/month, 400K GB-seconds | ~3,000 invocations/month |
| Firestore | 1 GiB storage, 20K writes/day, 50K reads/day | ~200 writes/day (15-min intervals) |
| Cloud Storage | 5 GB storage | Less than 10 MB (config + models) |
| Cloud Scheduler | 3 jobs free | 1 job used |

**After free tier:**
Once Firestore exceeds 1 GiB (typically many months in), costs are minimal at Indian pricing. Cloud Function compute remains negligible.

**Tips to stay within free tier:**
- Set `time_window` to only your actual commute hours (e.g. `07:00` to `09:00`, not a wide window)
- The system skips model retraining after the first daily run — all 15-minute runs after that are faster
- Use `*/30` instead of `*/15` for 30-minute intervals if you want to halve the invocation count

---

## Troubleshooting

**No Telegram message received:**
- Verify bot token: `https://api.telegram.org/botYOUR_TOKEN/getMe`
- Confirm the person has messaged the bot at least once before
- Verify their chat ID: have them send a message to the bot, then check `/getUpdates`
- Check Cloud Function logs: GCP Console → Cloud Functions → your function → **Logs**

**"left" command not working (bot does not respond):**
- Verify the webhook is set: `https://api.telegram.org/botYOUR_TOKEN/getWebhookInfo`
- If the `url` field is empty, re-run the `setWebhook` curl command from the Telegram Bot Setup section
- Confirm the Cloud Function allows unauthenticated requests (`--allow-unauthenticated` in the deploy command)
- The person must message the bot in a **direct chat**, not in a group

**Bot responded to "left" but messages are still arriving:**
- Check Firestore → `user_status` collection — a document named `{chat_id}_{today_date}` should exist with `left: true`
- Confirm the `chat_id` in `config.json` matches the one stored in Firestore (copy it exactly from `/getUpdates`)

**"Missing required environment variables" error:**
- All 5 environment variables must be set
- In GCP Console: Cloud Functions → your function → **Edit** → **Environment variables**

**Google Maps API error or ZERO_RESULTS:**
- Ensure the Directions API is enabled in your GCP project
- Simplify your waypoints — remove them one at a time to find the problem coordinate

**No ML predictions (only current times shown):**
- Normal for the first few days — at least 5 records needed per route
- Check Firestore → `travel_times` collection to confirm records are accumulating every 15 minutes

**Model not improving:**
- Check GCS bucket → `models/` prefix — `.joblib` files should exist
- To force a full retrain, delete the `.joblib` files from GCS — the next run retrains from scratch

**Cloud Function timeout:**
- Increase timeout: `--timeout 300s` in the deploy command (max 540s for Gen 1)
- The first run of the day takes the longest because it retrains all models; subsequent 15-minute runs are much faster

---

## Local Testing

To test locally (requires environment variables and GCP credentials):

```bash
export GOOGLE_MAPS_API_KEY=your_key
export TELEGRAM_BOT_TOKEN=your_token
export TELEGRAM_CHAT_IDS=your_chat_id
export OPENWEATHER_API_KEY=your_key
export GCS_BUCKET_NAME=your_bucket

# Authenticate with GCP for Firestore and GCS access
gcloud auth application-default login

python3 main.py
```

To test the webhook / "left" command handler locally, simulate a Telegram POST:

```bash
curl -X POST http://localhost:8080 \
  -H "Content-Type: application/json" \
  -d '{
    "message": {
      "chat": {"id": 123456789},
      "text": "left"
    }
  }'
```
