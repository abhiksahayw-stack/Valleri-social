import os
import re
import csv
import json
import time
import logging
import requests

from pathlib import Path
from dotenv import dotenv_values

# ==========================================
# CONFIGURATION
# ==========================================

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
LOGS = BASE / "logs"

DATA.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)

PROGRESS_FILE = DATA / "progress.json"

ENV = dotenv_values(BASE / ".env")

API_KEY = ENV.get("yt") or ENV.get("y2") or ENV.get("yt3")

if not API_KEY:
    raise RuntimeError("No YouTube API key found in creator-intelligence/.env")

BASE_URL = "https://www.googleapis.com/youtube/v3"

TARGET = 50
MIN_SUBSCRIBERS = 10000
MAX_SUBSCRIBERS = 500000
MIN_VIEWS = 10000
MIN_VIDEOS = 20
MIN_COMMENTS = 50
VIDEO_COUNT = 10

MAX_SEARCH_CALLS = int(ENV.get("MAX_SEARCH_CALLS", 30))

# ==========================================
# LOGGING
# ==========================================

logging.basicConfig(
    filename=LOGS / "discovery.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

# ==========================================
# SEARCH CATEGORIES
# ==========================================

NICHE_QUERIES = [
    "technology", "gaming", "personal finance",
    "education", "science", "fitness", "beauty",
    "fashion", "travel", "food", "cooking",
    "business", "entrepreneurship", "productivity",
    "automotive", "music", "entertainment",
    "lifestyle", "photography", "history", "sports",
    "DIY", "home improvement", "pets", "parenting",
    "motivation", "programming", "movies", "books",
    "comedy"
]

# ==========================================
# API REQUEST
# ==========================================

session = requests.Session()


def api(endpoint, params):

    request_params = dict(params)
    request_params["key"] = API_KEY

    try:
        response = session.get(
            f"{BASE_URL}/{endpoint}",
            params=request_params,
            timeout=30
        )

        data = response.json()

        if response.status_code != 200:
            error = data.get("error", {}).get(
                "message", "Unknown error"
            )

            logging.error("%s: %s", endpoint, error)
            print(f"[API ERROR] {endpoint}: {error}")

            if response.status_code in (403, 429):
                print("Check API quota, permissions and key restrictions.")

            return None

        return data

    except (requests.RequestException, ValueError) as error:
        logging.error("Request error: %s", error)
        print("[REQUEST ERROR]", error)
        return None


# ==========================================
# LOCAL STORAGE
# ==========================================

def save_json(filename, data):

    path = DATA / filename
    temp_path = path.with_suffix(path.suffix + ".tmp")

    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)

    os.replace(temp_path, path)


def save_csv(creators):

    path = DATA / "qualified_creators.csv"
    temp_path = path.with_suffix(".tmp")

    fields = [
        "name",
        "channel_id",
        "channel_url",
        "niche",
        "subscribers",
        "total_videos",
        "average_views_last_10",
        "average_comments_last_10",
        "email_candidates",
        "email_status"
    ]

    with open(temp_path, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for creator in creators:

            row = {
                key: creator.get(key, "")
                for key in fields
            }

            row["email_candidates"] = "; ".join(
                creator.get("email_candidates", [])
            )

            writer.writerow(row)

    os.replace(temp_path, path)


def load_progress():

    if PROGRESS_FILE.exists():

        try:
            with open(PROGRESS_FILE, "r", encoding="utf-8") as file:
                progress = json.load(file)

            progress.setdefault("discovered_channels", {})
            progress.setdefault("checked_ids", [])
            progress.setdefault("qualified", {})
            progress.setdefault("completed_queries", [])
            progress.setdefault("pending_ids", [])

            return progress

        except (json.JSONDecodeError, OSError):
            print("[WARNING] Progress file unreadable.")

    progress = {
        "discovered_channels": {},
        "checked_ids": [],
        "qualified": {},
        "completed_queries": [],
        "pending_ids": []
    }

    # Restore old results if available.
    old_results = DATA / "qualified_creators.json"

    if old_results.exists():

        try:
            with open(old_results, "r", encoding="utf-8") as file:
                previous = json.load(file)

            for creator in previous:
                progress["qualified"][creator["channel_id"]] = creator

            print("[RESTORED] Previous qualified creators:", len(previous))

        except (json.JSONDecodeError, OSError, KeyError):
            print("[WARNING] Could not restore old qualified results.")

    return progress


def save_progress(progress):

    temp_file = PROGRESS_FILE.with_suffix(".tmp")

    with open(temp_file, "w", encoding="utf-8") as file:
        json.dump(progress, file, indent=2, ensure_ascii=False)

    os.replace(temp_file, PROGRESS_FILE)


def sync_results(progress):

    save_json(
        "discovered_channels.json",
        list(progress["discovered_channels"].values())
    )

    qualified = list(progress["qualified"].values())

    save_json("qualified_creators.json", qualified)
    save_csv(qualified)


# ==========================================
# CHANNEL DISCOVERY
# ==========================================

def discover_channels(progress):

    print("\n========== CHANNEL DISCOVERY ==========\n")

    queries = NICHE_QUERIES[:MAX_SEARCH_CALLS]

    for index, niche in enumerate(queries, 1):

        if niche in progress["completed_queries"]:
            print(f"[SKIPPING SEARCH] {niche}")
            continue

        print(f"[SEARCH {index}/{len(queries)}] {niche}")

        result = api("search", {
            "part": "snippet",
            "q": niche,
            "type": "channel",
            "maxResults": 50
        })

        if not result:
            print("[RETRY LATER] Search failed.")
            continue

        for item in result.get("items", []):

            channel_id = item["id"]["channelId"]

            if channel_id not in progress["discovered_channels"]:

                progress["discovered_channels"][channel_id] = {
                    "channel_id": channel_id,
                    "channel_name": item["snippet"]["title"],
                    "niche": niche,
                    "channel_url": (
                        "https://www.youtube.com/channel/" + channel_id
                    )
                }

        progress["completed_queries"].append(niche)

        save_progress(progress)
        sync_results(progress)

        print(
            "Total unique channels:",
            len(progress["discovered_channels"])
        )

        time.sleep(0.2)

    return list(progress["discovered_channels"].values())


# ==========================================
# CHANNEL DETAILS
# ==========================================

def get_channel_details(channel_id):

    result = api("channels", {
        "part": "snippet,statistics,contentDetails",
        "id": channel_id
    })

    if not result or not result.get("items"):
        return None

    item = result["items"][0]

    stats = item.get("statistics", {})
    snippet = item.get("snippet", {})
    content = item.get("contentDetails", {})

    if stats.get("hiddenSubscriberCount"):
        return None

    return {
        "channel_id": channel_id,
        "name": snippet.get("title", ""),
        "description": snippet.get("description", ""),
        "subscribers": int(stats.get("subscriberCount", 0)),
        "total_videos": int(stats.get("videoCount", 0)),
        "total_views": int(stats.get("viewCount", 0)),
        "uploads_playlist": (
            content.get("relatedPlaylists", {}).get("uploads")
        )
    }


# ==========================================
# LATEST VIDEOS
# ==========================================

def get_latest_videos(playlist_id):

    if not playlist_id:
        return None

    result = api("playlistItems", {
        "part": "contentDetails",
        "playlistId": playlist_id,
        "maxResults": 10
    })

    if result is None:
        return None

    ids = [
        item["contentDetails"]["videoId"]
        for item in result.get("items", [])
    ]

    if not ids:
        return []

    result = api("videos", {
        "part": "statistics,snippet",
        "id": ",".join(ids),
        "maxResults": 50
    })

    if result is None:
        return None

    by_id = {}

    for item in result.get("items", []):

        stats = item.get("statistics", {})

        by_id[item["id"]] = {
            "video_id": item["id"],
            "title": item["snippet"].get("title", ""),
            "published_at": item["snippet"].get("publishedAt", ""),
            "views": int(stats.get("viewCount", 0)),
            "likes": int(stats.get("likeCount", 0)),
            "comments": int(stats.get("commentCount", 0)),
            "comments_available": "commentCount" in stats
        }

    # Preserve the upload playlist's latest-first order.
    return [by_id[vid] for vid in ids if vid in by_id]


# ==========================================
# EMAIL DETECTION
# ==========================================

EMAIL_REGEX = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)


def extract_email(description):

    matches = EMAIL_REGEX.findall(description or "")

    ignored = {
        "example@example.com",
        "email@example.com",
        "your@email.com"
    }

    return list(dict.fromkeys(
        email for email in matches
        if email.lower() not in ignored
    ))


# ==========================================
# ANALYSE CREATOR
# ==========================================

def analyse_creator(channel):

    channel_id = channel["channel_id"]

    details = get_channel_details(channel_id)

    if details is None:
        return None, False

    if not (
        MIN_SUBSCRIBERS
        <= details["subscribers"]
        < MAX_SUBSCRIBERS
    ):
        return None, True

    if details["total_videos"] < MIN_VIDEOS:
        return None, True

    videos = get_latest_videos(details["uploads_playlist"])

    if videos is None:
        return None, False

    if len(videos) < VIDEO_COUNT:
        return None, True

    videos = videos[:VIDEO_COUNT]

    avg_views = sum(v["views"] for v in videos) / VIDEO_COUNT

    if not all(v["comments_available"] for v in videos):
        return None, True

    avg_comments = sum(
        v["comments"] for v in videos
    ) / VIDEO_COUNT

    if avg_views < MIN_VIEWS:
        return None, True

    if avg_comments < MIN_COMMENTS:
        return None, True

    return {
        "channel_id": channel_id,
        "name": details["name"],
        "channel_url": channel["channel_url"],
        "niche": channel["niche"],
        "subscribers": details["subscribers"],
        "total_videos": details["total_videos"],
        "average_views_last_10": round(avg_views, 2),
        "average_comments_last_10": round(avg_comments, 2),
        "email_candidates": extract_email(details["description"]),
        "email_status": "not_required",
        "videos_analysed": videos
    }, True


# ==========================================
# MAIN ENGINE
# ==========================================

def main():

    print("\n======================================")
    print(" CREATOR INTELLIGENCE DISCOVERY v2.0")
    print("======================================")

    progress = load_progress()

    print("Search calls permitted:", MAX_SEARCH_CALLS)
    print("Target creators:", TARGET)
    print("Previously checked:", len(progress["checked_ids"]))
    print("Previously qualified:", len(progress["qualified"]))

    if len(progress["qualified"]) >= TARGET:
        print("\nTARGET ALREADY ACHIEVED!")
        sync_results(progress)
        return

    channels = discover_channels(progress)

    print("\nTotal unique channels:", len(channels))

    checked = set(progress["checked_ids"])

    for index, channel in enumerate(channels, 1):

        channel_id = channel["channel_id"]

        if channel_id in checked:
            continue

        if len(progress["qualified"]) >= TARGET:
            break

        print(
            f"\n[CHECKING {index}/{len(channels)}] "
            f"{channel['channel_name']}"
        )

        try:
            creator, completed = analyse_creator(channel)

        except Exception as error:
            logging.exception("Channel analysis failed: %s", channel_id)
            print("[TEMPORARY ERROR]", error)
            print("[SAVED FOR RETRY]", channel["channel_name"])
            continue

        if not completed:
            print("[RETRY LATER] Channel could not be fully analysed.")
            continue

        progress["checked_ids"].append(channel_id)
        checked.add(channel_id)

        if creator:

            progress["qualified"][channel_id] = creator

            print("QUALIFIED: " + creator["name"])
            print(
                "Qualified:",
                len(progress["qualified"]),
                "/", TARGET
            )

        else:
            print("Not qualified.")

        # Persist after every completed candidate.
        save_progress(progress)
        sync_results(progress)

        time.sleep(0.15)

    sync_results(progress)

    print("\n======================================")
    print(" DISCOVERY SESSION FINISHED")
    print("======================================")

    print("Channels discovered:", len(channels))
    print("Channels checked:", len(progress["checked_ids"]))
    print("Qualified creators:", len(progress["qualified"]))

    if len(progress["qualified"]) >= TARGET:
        print("TARGET OF 50 ACHIEVED!")

    else:
        print("More discovery is needed.")
        print("Restart the script to continue.")

    print("\nProgress saved in:", PROGRESS_FILE)
    print("Results stored in:", DATA)


if __name__ == "__main__":
    main()
