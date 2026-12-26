import json
from pathlib import Path
from collections import defaultdict

BASE = Path(__file__).resolve().parent.parent
ROOT = BASE / "creator_content"
OUT = BASE / "audience_overlap"
OUT.mkdir(exist_ok=True)

creators = sorted(p for p in ROOT.iterdir() if p.is_dir())

top_level = defaultdict(set)
all_participants = defaultdict(set)

missing = []
files_read = 0

for creator in creators:
    for post in creator.glob("Post_*"):
        path = post / "comments.json"

        if not path.exists():
            missing.append(str(path))
            continue

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            missing.append(str(path))
            continue

        files_read += 1

        for comment in data.get("comments", []):
            author = comment.get("author_channel_id")

            if author:
                top_level[author].add(creator.name)
                all_participants[author].add(creator.name)

            for reply in comment.get("replies", []):
                author = reply.get("author_channel_id")
                if author:
                    all_participants[author].add(creator.name)

def analyze(users, mode):
    total = len(users)
    if not total:
        print("No commenters found.")
        return

    n = len(creators)

    buckets = [
        ("Exactly 1", 1, 1),
        ("2-5", 2, 5),
        ("6-10", 6, 10),
        ("11-25", 11, 25),
        ("26-49", 26, 49),
        ("All 50", 50, 50),
    ]

    shared = sum(len(c) >= 2 for c in users.values())
    universal = sum(len(c) == n for c in users.values())

    print(f"\n{'='*45}")
    print(mode)
    print(f"{'='*45}")
    print(f"Unique commenters: {total:,}")
    print(f"Shared by 2+ creators: {shared:,}")
    print(f"Shared audience: {100*shared/total:.4f}%")
    print(f"Present across ALL {n} creators: {universal:,}")
    print(f"Universal overlap: {100*universal/total:.6f}%")

    results = []

    print("\nCreators commented on | People | Percentage")

    for label, low, high in buckets:
        count = sum(
            low <= len(c) <= high
            for c in users.values()
        )
        pct = 100 * count / total
        print(f"{label:22} | {count:7,} | {pct:.4f}%")
        results.append({
            "creators": label,
            "people": count,
            "percentage": pct
        })

    histogram = defaultdict(int)
    for c in users.values():
        histogram[len(c)] += 1

    report = {
        "mode": mode,
        "creator_count": n,
        "unique_commenters": total,
        "shared_commenters": shared,
        "shared_percentage": 100 * shared / total,
        "universal_commenters": universal,
        "universal_percentage": 100 * universal / total,
        "buckets": results,
        "exact_distribution": dict(sorted(histogram.items()))
    }

    (OUT / f"{mode}.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

print(f"Creators found: {len(creators)}")
print(f"Comment files read: {files_read}")
print(f"Missing/unreadable files: {len(missing)}")

analyze(top_level, "top_level_only")
analyze(all_participants, "including_replies")

print(f"\nReports saved in: {OUT}")
