import json
import os
import re
import time
import logging
from pathlib import Path
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import requests
from dotenv import dotenv_values

# ---------------- CONFIGURATION ----------------

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
OUTPUT = BASE / "creator_content"
CREATORS_FILE = DATA / "qualified_creators.json"
PROGRESS_FILE = OUTPUT / "progress.json"

ENV = dotenv_values(BASE / ".env")
API_KEY = ENV.get("yt") or ENV.get("y2") or ENV.get("yt3")

API = "https://www.googleapis.com/youtube/v3"
IST = ZoneInfo("Asia/Kolkata")
SESSION = requests.Session()

OUTPUT.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    filename=OUTPUT / "archiver.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

# ---------------- STORAGE ----------------

def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")

    with open(temp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    temp.replace(path)


def load_json(path, default):
    if not path.exists():
        return default

    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return default


def safe_name(name):
    name = re.sub(r'[\\/:*?"<>|]', "_", name)
    name = re.sub(r"\s+", "_", name.strip())
    return name[:70] or "Unknown_Creator"


# ---------------- YOUTUBE API ----------------

class QuotaExceeded(Exception):
    pass


class APIError(Exception):
    pass


def youtube_get(endpoint, params):
    if not API_KEY:
        raise APIError(
            "No YouTube API key found in creator-intelligence/.env (yt, y2 or yt3)."
        )

    request_params = dict(params)
    request_params["key"] = API_KEY

    for attempt in range(4):
        try:
            response = SESSION.get(
                f"{API}/{endpoint}",
                params=request_params,
                timeout=30
            )

            try:
                result = response.json()
            except ValueError:
                result = {}

            if response.status_code == 403:
                reasons = [
                    item.get("reason", "")
                    for item in result.get("error", {}).get("errors", [])
                ]

                if any("quotaExceeded" in reason for reason in reasons):
                    raise QuotaExceeded("YouTube API daily quota exceeded.")

                raise APIError(
                    result.get("error", {}).get(
                        "message", "YouTube API permission error"
                    )
                )

            if response.status_code >= 400:
                raise APIError(
                    result.get("error", {}).get(
                        "message", f"HTTP {response.status_code}"
                    )
                )

            return result

        except QuotaExceeded:
            raise
        except APIError:
            raise
        except requests.RequestException as e:
            if attempt == 3:
                raise APIError(f"Network error: {e}")

            time.sleep(2 ** attempt)

    raise APIError("Request failed.")


# ---------------- DATE HANDLING ----------------

def date_details(timestamp):
    if not timestamp:
        return {"utc": None, "ist": None}

    dt = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    dt = dt.astimezone(timezone.utc)

    return {
        "utc": dt.isoformat().replace("+00:00", "Z"),
        "ist": dt.astimezone(IST).isoformat()
    }


# ---------------- CHANNEL AND UPLOADS ----------------

def get_uploads_playlist(channel_id):
    result = youtube_get(
        "channels",
        {
            "part": "contentDetails,snippet",
            "id": channel_id
        }
    )

    items = result.get("items", [])

    if not items:
        raise APIError("Channel not found or inaccessible.")

    channel = items[0]

    return (
        channel["contentDetails"]["relatedPlaylists"]["uploads"],
        channel["snippet"].get("title", "")
    )


def get_latest_uploads(playlist_id):
    result = youtube_get(
        "playlistItems",
        {
            "part": "snippet,contentDetails",
            "playlistId": playlist_id,
            "maxResults": 10
        }
    )

    playlist_items = result.get("items", [])
    ids = []

    for item in playlist_items:
        video_id = item.get("contentDetails", {}).get("videoId")
        if video_id and video_id not in ids:
            ids.append(video_id)

    if not ids:
        return []

    details = youtube_get(
        "videos",
        {
            "part": "snippet,contentDetails,statistics,status",
            "id": ",".join(ids)
        }
    )

    by_id = {
        video["id"]: video
        for video in details.get("items", [])
    }

    videos = []

    for position, video_id in enumerate(ids):
        video = by_id.get(video_id)

        if not video:
            continue

        snippet = video.get("snippet", {})
        stats = video.get("statistics", {})
        content = video.get("contentDetails", {})

        published = (
            snippet.get("publishedAt")
            or playlist_items[position]["contentDetails"].get(
                "videoPublishedAt"
            )
            or playlist_items[position]["snippet"].get("publishedAt")
        )

        videos.append({
            "video_id": video_id,
            "title": snippet.get("title", ""),
            "description": snippet.get("description", ""),
            "published_at": date_details(published),
            "published_at_raw": published,
            "duration": content.get("duration"),
            "content_type": "short_or_regular_unverified",
            "views": int(stats.get("viewCount", 0)),
            "likes": int(stats.get("likeCount", 0)),
            "comments": int(stats.get("commentCount", 0)),
            "comments_available": "commentCount" in stats,
            "tags": snippet.get("tags", []),
            "category_id": snippet.get("categoryId"),
            "default_language": snippet.get("defaultLanguage"),
            "default_audio_language": snippet.get("defaultAudioLanguage"),
            "thumbnail_urls": {
                key: value.get("url")
                for key, value in snippet.get("thumbnails", {}).items()
            },
            "privacy_status": video.get("status", {}).get("privacyStatus"),
            "url": f"https://www.youtube.com/watch?v={video_id}",
            "shorts_url": f"https://www.youtube.com/shorts/{video_id}"
        })

    # Sort by actual publication time, newest first.
    # Python's sort is stable, preserving playlist order for ties.
    videos.sort(
        key=lambda v: v.get("published_at_raw") or "",
        reverse=True
    )

    return videos[:10]


# ---------------- CREATOR ARCHIVING ----------------

def archive_creator(creator, progress):
    channel_id = creator["channel_id"]
    creator_name = creator.get("name", "Unknown Creator")

    folder_name = f"{safe_name(creator_name)}__{channel_id}"
    creator_folder = OUTPUT / folder_name
    creator_folder.mkdir(parents=True, exist_ok=True)

    creator_state = progress["creators"].setdefault(
        channel_id,
        {
            "name": creator_name,
            "folder": folder_name,
            "status": "pending",
            "video_ids": [],
            "completed_posts": []
        }
    )

    print(f"\nCREATOR: {creator_name}")

    # Keep the original selected 10-video snapshot on restart.
    if not creator_state.get("video_ids"):
        playlist_id, actual_name = get_uploads_playlist(channel_id)
        videos = get_latest_uploads(playlist_id)

        if actual_name:
            creator_state["youtube_channel_name"] = actual_name

        creator_state["video_ids"] = [
            video["video_id"] for video in videos
        ]
        creator_state["snapshot_created_at"] = (
            datetime.now(timezone.utc).isoformat()
        )
        creator_state["status"] = "in_progress"

        save_json(PROGRESS_FILE, progress)

        # Store the selected video details so a restart doesn't
        # change the Post_1 to Post_10 assignments.
        creator_state["video_metadata"] = videos
        save_json(PROGRESS_FILE, progress)

    videos = creator_state.get("video_metadata", [])

    for index, video in enumerate(videos, start=1):
        post_folder = creator_folder / f"Post_{index}"
        post_folder.mkdir(parents=True, exist_ok=True)

        metadata_file = post_folder / "metadata.json"
        existing = load_json(metadata_file, {})

        if existing.get("video_id") == video["video_id"]:
            print(f"  Post_{index}: already saved — skipping")
            continue

        metadata = {
            "creator": {
                "name": creator_name,
                "channel_id": channel_id,
                "channel_url": creator.get("channel_url")
            },
            "post_number": index,
            "video": video,
            "archive": {
                "saved_at_utc": datetime.now(
                    timezone.utc
                ).isoformat(),
                "snapshot_created_at": creator_state.get(
                    "snapshot_created_at"
                ),
                "comments_status": "not_fetched_yet",
                "transcript_status": "not_fetched_yet"
            }
        }

        save_json(metadata_file, metadata)

        creator_state["completed_posts"] = sorted(
            set(creator_state.get("completed_posts", []) + [index])
        )

        save_json(PROGRESS_FILE, progress)

        print(
            f"  Post_{index}: SAVED | "
            f"{video['title'][:65]} | "
            f"{video['published_at'].get('ist')}"
        )

    creator_state["status"] = (
        "completed"
        if len(creator_state.get("completed_posts", [])) == len(videos)
        else "in_progress"
    )

    save_json(PROGRESS_FILE, progress)


# ---------------- MAIN ----------------

def main():
    if not CREATORS_FILE.exists():
        print("ERROR: qualified_creators.json not found.")
        return

    creators = load_json(CREATORS_FILE, [])

    if not isinstance(creators, list):
        print("ERROR: Creator file must contain a JSON list.")
        return

    progress = load_json(
        PROGRESS_FILE,
        {
            "project": "Creator Content Archive",
            "version": 1,
            "creators": {}
        }
    )

    print("=" * 55)
    print("       CREATOR CONTENT ARCHIVER")
    print("=" * 55)
    print("Qualified creators:", len(creators))
    print("Output folder:", OUTPUT)
    print("Resume enabled: YES")
    print("=" * 55)

    completed = 0
    failed = 0

    for number, creator in enumerate(creators, start=1):
        print(f"\n[{number}/{len(creators)}]")

        try:
            archive_creator(creator, progress)
            completed += 1

        except QuotaExceeded as e:
            print("\nSTOPPED:", e)
            print("Progress has been saved. Run the script again later.")
            break

        except Exception as e:
            failed += 1
            print("ERROR:", str(e))
            logging.exception(
                "Failed creator %s", creator.get("channel_id")
            )

            channel_id = creator.get("channel_id")
            if channel_id:
                state = progress["creators"].setdefault(
                    channel_id, {"name": creator.get("name")}
                )
                state["last_error"] = str(e)
                state["status"] = "error"
                save_json(PROGRESS_FILE, progress)

    total_posts = sum(
        len(state.get("completed_posts", []))
        for state in progress["creators"].values()
    )

    print("\n" + "=" * 55)
    print("ARCHIVING SESSION FINISHED")
    print("Creators processed this session:", completed)
    print("Creator errors:", failed)
    print("Posts saved:", total_posts)
    print("Progress file:", PROGRESS_FILE)
    print("Output folder:", OUTPUT)
    print("=" * 55)


if __name__ == "__main__":
    main()
