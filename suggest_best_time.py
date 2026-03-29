import requests
import datetime
import firebase_admin
from firebase_admin import credentials, firestore
import logging
import pytz
from statistics import mean, stdev


def suggest_best_time(request):
    # Calculate start and end timestamps for the past two months
    end_timestamp = datetime.datetime.now()
    start_timestamp = end_timestamp - datetime.timedelta(days=60)  # Two months ago

    # Query Firestore for travel times within the past two months on weekdays
    travel_times_ref = db.collection('travel_times')
    query = travel_times_ref.where('timestamp', '>=', start_timestamp).where('timestamp', '<=', end_timestamp).stream()

    relevant_data = []
    for doc in query:
        data = doc.to_dict()
        if data['timestamp'].weekday() < 5:  # Check if it's Monday to Friday
            relevant_data.append(data)

    # Analyze data to suggest best time
    best_time = min(relevant_data, key=lambda x: x['travel_time'])

    return f"Suggested best time to leave: {best_time['time']} with travel time {best_time['travel_time']} minutes", 200


# Initialize Firebase Admin SDK
cred = credentials.ApplicationDefault()
firebase_admin.initialize_app(cred)
db = firestore.client()

# Setup logging
logging.basicConfig(level=logging.INFO)

# Define your routes with meaningful names and varying numbers of waypoints (latitude and longitude)
routes = [
    {"route_name": "McD",
     "waypoints": "via:12.912390068498267,77.6368330081858|via:12.909465036718403,77.63802493064091|via:12.909306985254089,77.64143007788277"},
    {"route_name": "Kebarbiq",
     "waypoints": "via:12.912400556419133,77.63681854072084|via:12.912265592092604,77.64465339097154"}
]


def get_travel_time(api_key, origin, destination, departure_time, waypoints):
    url = "https://maps.googleapis.com/maps/api/directions/json"
    params = {
        "origin": origin,
        "destination": destination,
        "departure_time": departure_time,
        "waypoints": waypoints,
        "key": api_key
    }

    response = requests.get(url, params=params)
    data = response.json()

    if response.status_code == 200 and data['status'] == 'OK':
        travel_time = data['routes'][0]['legs'][0]['duration']['value']
        return travel_time / 60  # convert seconds to minutes
    else:
        logging.error(f"Error fetching data from Google Maps API: {data}")
        raise Exception("Error fetching data from Google Maps API")


def send_telegram_message(message, bot_token, chat_id):
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    data = {
        "chat_id": chat_id,
        "text": message
    }
    response = requests.post(url, data=data)
    if response.status_code != 200:
        logging.error(f"Error sending message to Telegram: {response.text}")


def analyze_historical_data(origin, destination):
    ist_tz = pytz.timezone('Asia/Kolkata')
    now_ist = datetime.datetime.now(ist_tz)
    current_day = now_ist.strftime('%A')
    current_time = now_ist.time()

    # Calculate start and end timestamps for the past three months
    end_timestamp = now_ist
    start_timestamp = end_timestamp - datetime.timedelta(days=90)

    # Query Firestore for travel times within the past three months on the same day of the week and time range
    travel_times_ref = db.collection('travel_times')
    query = travel_times_ref.where('timestamp', '>=', start_timestamp).where('timestamp', '<=', end_timestamp).stream()

    relevant_data = {"McD": [], "Kebarbiq": []}  # dictionary to store travel times for each route
    for doc in query:
        data = doc.to_dict()
        timestamp = data['timestamp']
        if timestamp.weekday() == now_ist.weekday() and abs((timestamp.time().hour * 60 + timestamp.time().minute) - (
                current_time.hour * 60 + current_time.minute)) <= 10:
            relevant_data[data['route']].append(data['travel_time'])

    if len(relevant_data["McD"]) >= 2 and len(relevant_data["Kebarbiq"]) >= 2:
        avg_travel_time = {"McD": mean(relevant_data["McD"]), "Kebarbiq": mean(relevant_data["Kebarbiq"])}
        travel_time_stdev = {"McD": stdev(relevant_data["McD"]), "Kebarbiq": stdev(relevant_data["Kebarbiq"])}
        return avg_travel_time, travel_time_stdev
    else:
        return None, None


def collect_data(request):
    api_key = "AIzaSyBAfp86xV0c2zDP6FERRQfpqIh1clzaS5Y"
    origin = "12.91555071105783, 77.63655182106179"
    destination = "12.899796687422068, 77.64455418798626"

    # Example Telegram bot token and chat ID
    telegram_bot_token = "7494824874:AAEGhOWBaH5Kx72-dH607fTZTwmXxeGH8VY"
    telegram_chat_id = "-953917368"

    ist_tz = pytz.timezone('Asia/Kolkata')
    now_ist = datetime.datetime.now(ist_tz)  # current IST time
    departure_time = int(now_ist.timestamp())  # current time in Unix timestamp

    try:
        for route in routes:
            travel_time = get_travel_time(api_key, origin, destination, departure_time, route["waypoints"])

            data = {
                'timestamp': now_ist,
                'origin': origin,
                'destination': destination,
                'route': route["route_name"],
                'travel_time': travel_time
            }

            # Store data in Firestore
            db.collection('travel_times').add(data)

            # Detailed logging
            logging.info(f"Data collected and stored successfully for Route {route['route_name']}:")
            logging.info(f"Timestamp (IST): {now_ist}")
            logging.info(f"Weekday: {now_ist.strftime('%A')}")
            logging.info(f"Time: {now_ist.strftime('%H:%M:%S')}")
            logging.info(f"Travel time for Route {route['route_name']}: {travel_time} minutes")

        avg_travel_time, travel_time_stdev = analyze_historical_data(origin, destination)

        if avg_travel_time is not None:
            best_route = min(avg_travel_time, key=avg_travel_time.get)
            current_travel_times = {
                route["route_name"]: get_travel_time(api_key, origin, destination, departure_time, route["waypoints"])
                for route in routes}

            routes_info = []
            for route in routes:
                route_name = route['route_name']
                if route_name in current_travel_times:
                    routes_info.append(f"{route_name}: {current_travel_times[route_name]} minutes")

            routes_info_str = ', '.join(routes_info)

            if current_travel_times[best_route] <= avg_travel_time[best_route] - travel_time_stdev[best_route]:
                message = f"Good time to leave now via Route {best_route}! Current travel time is {current_travel_times[best_route]} minutes, which is better than usual."
                send_telegram_message(message, telegram_bot_token, telegram_chat_id)
            else:
                message = f"Not a good time to leave now via any route. Current travel times: {routes_info_str}."
                send_telegram_message(message, telegram_bot_token, telegram_chat_id)
        # else:
        # message = f"Current travel times: {routes_info_str}. Not enough historical data to determine if it's a good time to leave."

        return f"Data collected: Travel times for routes", 200
    except Exception as e:
        logging.error(f"Error during data collection: {str(e)}")
        return f"Error during data collection: {str(e)}", 500


# Example function call (for local testing)
if __name__ == "__main__":
    collect_data(None)
