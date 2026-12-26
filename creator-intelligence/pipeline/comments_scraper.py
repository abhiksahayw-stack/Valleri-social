import json
import time
from pathlib import Path

import requests
from dotenv import dotenv_values

BASE = Path(__file__).resolve().parent.parent
ARCHIVE = BASE / "creator_content"

ENV = dotenv_values(BASE / ".env")
KEYS = [
    (name, ENV.get(name))
    for name in ("yt", "yt2", "y2", "yt3")
    if ENV.get(name)
]
KEY_INDEX = 0

API = "https://www.googleapis.com/youtube/v3"
SESSION = requests.Session()


class QuotaExceeded(Exception):
    pass


class CommentsDisabled(Exception):
    pass


def save_json(path, data):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    temp.replace(path)


def youtube_get(endpoint, params):
    global KEY_INDEX

    for attempt in range(6):
        if KEY_INDEX >= len(KEYS):
            raise QuotaExceeded("All YouTube API keys exhausted")

        name, key = KEYS[KEY_INDEX]
        request_params = {**params, "key": key}

        try:
            response = SESSION.get(
                f"{API}/{endpoint}",
                params=request_params,
                timeout=45
            )
        except requests.RequestException:
            if attempt == 5:
                raise RuntimeError("Network retries exhausted") from None
            time.sleep(min(2 ** (attempt + 1), 60))
            continue

        if response.status_code == 200:
            return response.json()

        try:
            error = response.json().get("error", {})
        except ValueError:
            error = {}

        reasons = {
            item.get("reason", "")
            for item in error.get("errors", [])
        }

        if reasons & {"quotaExceeded", "dailyLimitExceeded"}:
            print(f"Quota exhausted for {name}")
            KEY_INDEX += 1

            if KEY_INDEX >= len(KEYS):
                raise QuotaExceeded("All YouTube API keys exhausted")

            print(f"Switching to {KEYS[KEY_INDEX][0]}")
            return youtube_get(endpoint, params)

        if "commentsDisabled" in reasons:
            raise CommentsDisabled()

        if response.status_code in (429, 500, 502, 503, 504):
            delay = min(2 ** (attempt + 1), 60)
            print(f"Temporary HTTP {response.status_code}; retry in {delay}s")
            time.sleep(delay)
            continue

        raise RuntimeError(
            f"HTTP {response.status_code}: "
            f"{error.get('message', 'Unknown API error')}"
        )

    raise RuntimeError("API retries exhausted")


def normalize_comment(item):
    s = item.get("snippet", {})

    return {
        "comment_id": item["id"],
        "parent_id": s.get("parentId"),
        "author": s.get("authorDisplayName"),
        "author_channel_id": (
            s.get("authorChannelId") or {}
        ).get("value"),
        "author_channel_url": s.get("authorChannelUrl"),
        "text": s.get("textOriginal", s.get("textDisplay", "")),
        "likes": s.get("likeCount", 0),
        "published_at": s.get("publishedAt"),
        "updated_at": s.get("updatedAt")
    }


def get_replies(parent_id):
    replies = []
    token = None

    while True:
        params = {
            "part": "snippet",
            "parentId": parent_id,
            "maxResults": 100,
            "textFormat": "plainText"
        }

        if token:
            params["pageToken"] = token

        data = youtube_get("comments", params)

        replies.extend(
            normalize_comment(item)
            for item in data.get("items", [])
        )

        token = data.get("nextPageToken")

        if not token:
            break

    return replies


def scrape_video(folder, metadata):
    video_id = metadata["video"]["video_id"]
    output = folder / "comments.json"

    if output.exists():
        try:
            old = json.loads(output.read_text(encoding="utf-8"))
            if (
                old.get("video_id") == video_id
                and old.get("status") in ("completed", "comments_disabled")
            ):
                return "skipped"
        except (ValueError, OSError):
            pass

    comments = []
    token = None
    status = "completed"

    try:
        while True:
            params = {
                "part": "snippet",
                "videoId": video_id,
                "maxResults": 100,
                "textFormat": "plainText",
                "order": "time"
            }

            if token:
                params["pageToken"] = token

            data = youtube_get("commentThreads", params)

            for thread in data.get("items", []):
                snippet = thread["snippet"]
                top = normalize_comment(snippet["topLevelComment"])

                reply_count = snippet.get("totalReplyCount", 0)

                top["total_reply_count"] = reply_count
                top["replies"] = []

                if reply_count > 0:
                    top["replies"] = get_replies(top["comment_id"])

                comments.append(top)

            token = data.get("nextPageToken")

            if not token:
                break

    except CommentsDisabled:
        status = "comments_disabled"

    save_json(output, {
        "video_id": video_id,
        "status": status,
        "top_level_count": len(comments),
        "reply_count": sum(len(c["replies"]) for c in comments),
        "comments": comments
    })

    return status


def main():
    if not KEYS:
        raise SystemExit("No YouTube API key found.")

    files = sorted(ARCHIVE.glob("*/Post_*/metadata.json"))

    print(f"Videos found: {len(files)}")

    completed = 0
    skipped = 0
    failed = 0

    for i, file in enumerate(files, 1):
        try:
            metadata = json.loads(file.read_text(encoding="utf-8"))
            folder = file.parent

            result = scrape_video(folder, metadata)

            if result == "skipped":
                skipped += 1
                continue

            completed += 1
            print(
                f"[{i}/{len(files)}] "
                f"{folder.parent.name} / {folder.name}: {result}"
            )

        except QuotaExceeded as exc:
            print(f"\nSTOPPED: {exc}")
            print("Completed videos are saved. Run again later.")
            break

        except Exception as exc:
            failed += 1
            print(f"ERROR: {file.parent}: {exc}")

    print("\nSession summary")
    print("Completed:", completed)
    print("Already saved:", skipped)
    print("Failed:", failed)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Completed videos are preserved.")
