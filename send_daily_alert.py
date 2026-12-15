import os
from datetime import datetime

import requests

from app import MODEL_PATH, NPT, get_live_mos_forecasts

# Cities shown every day. Alerts are checked for all locations.
MAIN_CITIES = ["Kathmandu", "Pokhara", "Biratnagar", "Janakpur", "Nepalgunj", "Jumla"]


def build_message():
    df, _, _ = get_live_mos_forecasts(str(MODEL_PATH))
    today = datetime.now(NPT).strftime("%Y-%m-%d")
    today_df = df[df["date_str"] == today]
    if today_df.empty:
        raise RuntimeError(f"No forecast found for {today}")

    lines = [f"🌧️ Nepal rain forecast for {today}", ""]

    alerts = today_df[today_df["alert"] != "Normal"].sort_values("prob_50mm", ascending=False)
    if alerts.empty:
        lines.append("✅ No heavy rain alerts today.")
    else:
        lines.append("⚠️ Heavy rain risk (50 mm or more in a day):")
        for _, row in alerts.iterrows():
            lines.append(f"{row['alert']}: {row['location']} ({row['prob_50mm']:.0%})")

    lines += ["", "Expected rain in main cities:"]
    for city in MAIN_CITIES:
        for _, row in today_df[today_df["location"] == city].iterrows():
            lines.append(f"{city}: {row['expected_mm']:.1f} mm, {row['temp_mean_c']:.0f} °C average")

    lines += ["", "Unofficial student project. For official warnings, check Nepal's Department of Hydrology and Meteorology."]
    return "\n".join(lines)


def send(message):
    token = os.environ["TELEGRAM_BOT_TOKEN"]
    chat_id = os.environ["TELEGRAM_CHAT_ID"]
    response = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={"chat_id": chat_id, "text": message},
        timeout=20,
    )
    if not response.ok:
        raise RuntimeError(f"Telegram error: {response.text}")
    print("Alert sent.")


if __name__ == "__main__":
    send(build_message())