import json
from pathlib import Path
from collections import Counter, defaultdict

BASE = Path(__file__).resolve().parent.parent
ARCHIVE = BASE / "creator_content"
OUTPUT = BASE / "audience_analysis_v2"

OUTPUT.mkdir(exist_ok=True)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    temp.replace(path)


def percent(n, total):
    return round(100 * n / total, 2) if total else None


def get_authors(comments, include_replies):
    authors = set()
    unidentified = 0

    for comment in comments:
        items = [comment]

        if include_replies:
            items += comment.get("replies", [])

        for item in items:
            author_id = item.get("author_channel_id")

            if author_id:
                authors.add(author_id)
            else:
                unidentified += 1

    return authors, unidentified


def analyze_mode(posts, include_replies):
    observed = [
        p for p in posts
        if p["status"] == "completed"
    ]

    baseline = next(
        (p for p in observed if p["number"] == 10),
        None
    )

    original = None

    if baseline is not None:
        original, _ = get_authors(
            baseline["comments"], include_replies
        )

    seen = set()
    missing_before = []
    appearances = defaultdict(list)
    metrics = []
    cohorts = []

    for post in posts:
        number = post["number"]

        row = {
            "post_number": number,
            "video_id": post["video_id"],
            "title": post["title"],
            "published_at": post["published_at"],
            "status": post["status"]
        }

        if post["status"] != "completed":
            missing_before.append(number)
            metrics.append(row)
            continue

        current, unidentified = get_authors(
            post["comments"], include_replies
        )

        first_observed = current - seen
        returning = current & seen

        if number == 10:
            first_observed = set()
            returning = set()

        if original is not None:
            original_present = current & original
            intermediate = returning - original

            original_count = len(original_present)
            original_share = percent(
                original_count, len(current)
            )
            original_retention = percent(
                original_count, len(original)
            )
            intermediate_count = len(intermediate)
        else:
            original_count = None
            original_share = None
            original_retention = None
            intermediate_count = None

        # Earlier missing posts make first-time
        # status uncertain for newly observed authors.
        if missing_before:
            confirmed_new = None
            uncertain_new = len(first_observed)
        else:
            confirmed_new = len(first_observed)
            uncertain_new = 0

        row.update({
            "unique_commenters": len(current),
            "unidentified_comments": unidentified,

            "first_observed_count": len(first_observed),
            "first_observed_share_pct": percent(
                len(first_observed), len(current)
            ),

            "confirmed_new_count": confirmed_new,
            "uncertain_first_observed_count": uncertain_new,

            "returning_from_any_observed_post": len(returning),
            "returning_share_pct": percent(
                len(returning), len(current)
            ),

            "original_audience_count": original_count,
            "original_audience_share_pct": original_share,
            "original_audience_retention_pct": original_retention,

            "intermediate_returning_count": intermediate_count,

            "earlier_missing_posts": list(missing_before)
        })

        for author_id in current:
            appearances[author_id].append(number)

        cohorts.append((number, current))
        metrics.append(row)
        seen.update(current)

    matrix = []

    for i, (source_num, source) in enumerate(cohorts):
        for target_num, target in cohorts[i:]:
            overlap = source & target

            matrix.append({
                "source_post": source_num,
                "target_post": target_num,
                "source_audience": len(source),
                "target_audience": len(target),
                "overlap_count": len(overlap),
                "source_retention_pct": percent(
                    len(overlap), len(source)
                ),
                "target_audience_share_pct": percent(
                    len(overlap), len(target)
                )
            })

    profiles = []

    for author_id, numbers in appearances.items():
        profiles.append({
            "author_channel_id": author_id,
            "appearance_count": len(numbers),
            "posts_appeared_on": numbers,
            "first_observed_post": numbers[0],
            "last_observed_post": numbers[-1],
            "original_audience": (
                author_id in original
                if original is not None else None
            )
        })

    frequency = Counter(
        len(numbers) for numbers in appearances.values()
    )

    return {
        "include_replies": include_replies,
        "observed_posts": len(observed),
        "missing_posts": [
            p["number"] for p in posts
            if p["status"] != "completed"
        ],
        "baseline_post": 10 if baseline else None,
        "original_audience_size": (
            len(original) if original is not None else None
        ),
        "total_unique_identified_commenters": len(seen),
        "posts": metrics,
        "cohort_matrix": matrix,
        "appearance_frequency": {
            str(n): frequency.get(n, 0)
            for n in range(1, 11)
        },
        "commenter_profiles": profiles
    }


def analyze_creator(folder):
    files = list(folder.glob("Post_*/metadata.json"))

    if not files:
        return "failed"

    posts = []
    creator = None

    for file in files:
        metadata = load_json(file)
        creator = metadata["creator"]
        video = metadata["video"]
        number = int(metadata["post_number"])

        comments_file = file.parent / "comments.json"
        status = "missing"
        comments = []

        if comments_file.exists():
            data = load_json(comments_file)

            if data.get("video_id") != video["video_id"]:
                raise ValueError(
                    f"Video ID mismatch: {file.parent}"
                )

            status = data.get("status", "unknown")

            if status == "completed":
                comments = data.get("comments", [])

        posts.append({
            "number": number,
            "video_id": video["video_id"],
            "title": video.get("title"),
            "published_at": video.get("published_at"),
            "status": status,
            "comments": comments
        })

    numbers = [p["number"] for p in posts]

    if len(numbers) != len(set(numbers)):
        raise ValueError("Duplicate post numbers")

    # Add placeholders for missing metadata.
    for number in range(1, 11):
        if number not in numbers:
            posts.append({
                "number": number,
                "video_id": None,
                "title": None,
                "published_at": None,
                "status": "missing_metadata",
                "comments": []
            })

    posts.sort(key=lambda p: p["number"], reverse=True)

    coverage = sum(
        p["status"] == "completed" for p in posts
    )

    result = {
        "creator_folder": folder.name,
        "creator": creator,
        "analysis_order": "oldest_to_newest",
        "expected_posts": 10,
        "observed_posts": coverage,
        "coverage_pct": percent(coverage, 10),
        "coverage_status": (
            "complete" if coverage == 10 else "partial"
        ),
        "post_statuses": {
            str(p["number"]): p["status"]
            for p in posts
        },
        "top_level_only": analyze_mode(posts, False),
        "all_participants": analyze_mode(posts, True)
    }

    save_json(OUTPUT / f"{folder.name}.json", result)

    return result["coverage_status"]


def main():
    folders = sorted(
        p for p in ARCHIVE.iterdir()
        if p.is_dir() and any(p.glob("Post_*/metadata.json"))
    )

    summary = Counter()

    print(f"Creators found: {len(folders)}")

    for i, folder in enumerate(folders, 1):
        try:
            status = analyze_creator(folder)
            summary[status] += 1

            print(
                f"[{i}/{len(folders)}] "
                f"{folder.name}: {status}"
            )

        except Exception as exc:
            summary["failed"] += 1
            print(f"ERROR: {folder.name}: {exc}")

    print("\nAnalysis summary")
    print("Complete:", summary["complete"])
    print("Partial:", summary["partial"])
    print("Failed:", summary["failed"])
    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()
