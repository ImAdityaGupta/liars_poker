"""Read-only structural audit of a local Bluffy backup; never print identities."""
import collections
import json
from pathlib import Path

BACKUP = Path(r"C:\Users\adidh\Documents\bluffy-backups\2026-11-24T11-58-01")


def audit(name):
    with (BACKUP / (name + ".json")).open(encoding="utf-8-sig") as handle:
        rows = json.load(handle)
    if not isinstance(rows, list):
        return {"container_type": type(rows).__name__, "keys": list(rows)[:20]}
    result = {"rows": len(rows)}
    if not rows:
        return result
    keys = sorted(set().union(*(row.keys() for row in rows)))
    result["fields"] = keys
    result["non_null"] = {key: sum(row.get(key) is not None for row in rows) for key in keys}
    for key in ("game", "source", "policy", "bot", "coached", "human_seat", "status"):
        if key in keys:
            counts = collections.Counter(str(row.get(key)) for row in rows)
            result[key] = dict(counts.most_common(30))
    for key in ("user_id", "guest_id"):
        if key in keys:
            counts = collections.Counter(row.get(key) for row in rows if row.get(key))
            result[key + "_coverage"] = {"unique": len(counts), "top_counts": sorted(counts.values(), reverse=True)[:20]}
    for key in ("created_at", "finished_at", "started_at"):
        dates = [row[key] for row in rows if row.get(key)]
        if dates:
            result[key + "_range"] = [min(dates), max(dates)]
    for key in ("hands", "history", "moves", "cards"):
        values = [row[key] for row in rows if row.get(key) is not None]
        if values:
            first = values[0]
            result[key + "_structure"] = {"types": dict(collections.Counter(type(v).__name__ for v in values)),
                "lengths": dict(collections.Counter(len(v) for v in values if hasattr(v, "__len__"))),
                "first_item_type": type(first[0]).__name__ if isinstance(first, list) and first else None,
                "object_keys": list(first) if isinstance(first, dict) else None}
    return result


if __name__ == "__main__":
    print(json.dumps({name: audit(name) for name in ("games", "guest_games", "duels", "duel_games", "duel_hands", "duel_cards", "duel_claims")}, indent=2))
