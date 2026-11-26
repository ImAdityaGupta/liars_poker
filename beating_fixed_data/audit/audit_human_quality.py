"""Replay backup records against local rules. Reads sources; writes aggregate output only."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from liars_poker.core import GameSpec, validate_deal
from liars_poker.env import Rules, resolve_terminal_winner
from liars_poker.infoset import CALL, EXACT, InfoSet
from audit_human_backup import BACKUP


def read(name):
    with (BACKUP / (name + ".json")).open(encoding="utf-8-sig") as handle:
        return json.load(handle)


def concentration(rows, key="user_id"):
    counts = sorted(Counter(r[key] for r in rows).values(), reverse=True)
    return {"players": len(counts), "top5_share": sum(counts[:5]) / max(1, len(rows)),
            "top10_share": sum(counts[:10]) / max(1, len(rows)), "top20_share": sum(counts[:20]) / max(1, len(rows)),
            "players_at_least_100_hands": sum(n >= 100 for n in counts), "top_counts": counts[:20]}


games = read("games")
guests = read("guest_games")
specs = {}
for row in read("duel_games"):
    if row["game"] == "showdown":
        continue
    kinds = ("RankHigh", "Pair", "TwoPair", "Trips")
    if row["n_claims"] == 30:
        kinds += ("Quads",)
    elif row["n_claims"] == 69:
        kinds += ("FullHouse", "Quads")
    specs[row["game"]] = GameSpec(row["ranks"], row["suits"], row["hand_size"], kinds,
                                  True, row["exact"], row["hand_size_p2"])
rules = {key: Rules(spec) for key, spec in specs.items()}


def check(row):
    spec, rule = specs[row["game"]], rules[row["game"]]
    hands = tuple(tuple(sorted(c["rank"] if isinstance(c, dict) else c for c in hand)) for hand in row["hands"])
    try:
        validate_deal(spec, hands)
    except ValueError:
        return "invalid_deal", 0
    history = tuple(row["history"])
    for index, action in enumerate(history):
        if action not in rule.legal_actions_for(InfoSet(index % 2, hands[index % 2], history[:index])):
            return "illegal_action", 0
    human_actions = sum(index % 2 == row["human_seat"] for index in range(len(history)))
    if not history or history[-1] not in (CALL, EXACT):
        return "nonterminal", human_actions
    winner = int(resolve_terminal_winner(spec, history, *hands) == "P2")
    if (winner == row["human_seat"]) != row["won"]:
        return "outcome_mismatch", human_actions
    return "valid_terminal", human_actions


report = {"backup": str(BACKUP), "games": len(games), "guest_games": len(guests),
          "played_at_range": [min(r["played_at"] for r in games), max(r["played_at"] for r in games)],
          "all_account_concentration": concentration(games)}
for label, rows in (("account", games), ("guest", guests)):
    status = Counter()
    per_game = defaultdict(Counter)
    accepted = []
    human_actions = 0
    for row in rows:
        state, actions = check(row)
        status[state] += 1
        per_game[row["game"]][state] += 1
        if state == "valid_terminal" and row["source"] == "free" and not row["coached"]:
            if not row.get("peeked", False) and not row.get("forfeit", False):
                accepted.append(row)
                human_actions += actions
    report[label] = {"replay_status": dict(status), "per_game_replay": dict(per_game),
                     "free_uncoached_valid_hands": len(accepted), "human_decisions": human_actions,
                     "by_game": dict(Counter(r["game"] for r in accepted))}
    if label == "account":
        report[label]["concentration"] = concentration(accepted)
        huge = [r for r in accepted if r["game"] == "huge"]
        report[label]["huge_concentration"] = concentration(huge)
        report[label]["huge_bot_versions"] = dict(Counter(r["bot"] for r in huge))
        report[label]["huge_policy_variants"] = dict(Counter(
            "v3_tables" if "Bluffy v3" in str(r["policy"]) else "D8M" if "D8M" in str(r["policy"]) else "June" if "20260626" in str(r["policy"]) else "unknown" for r in huge))
        report[label]["duplicate_row_ids"] = len(rows) - len({r["id"] for r in rows})

duels = {r["id"]: r for r in read("duels")}
duel_hands = read("duel_hands")
report["duel_hand_types"] = dict(Counter("human_vs_bot" if duels[r["duel"]]["p1"] is None else "human_vs_human" for r in duel_hands))
report["duel_endings"] = dict(Counter(str(r["ended"]) for r in duel_hands))
report["duel_bot_duplicate_links_in_games"] = sum(r["duel_id"] is not None for r in games)
duel_by_key = {(row["duel"], row["n"]): row for row in duel_hands}
report["duel_link_join_matches"] = sum((row["duel_id"], row["duel_hand"]) in duel_by_key for row in games if row["duel_id"] is not None)
report["completed_human_vs_human_duel_hands"] = sum(row["winner"] is not None and duels[row["duel"]]["p1"] is not None for row in duel_hands)
report["caveats"] = [
    "Accounts are not verified distinct people; guest IDs are browser identities.",
    "The account games table does not retain peeked/forfeit flags; matching terminal results do not rule out all assisted play.",
    "Daily, daily Showdown and duel rows are excluded from the initial free-play subset, not discarded from the source.",
    "This is structural validation, not an estimate of predictive skill or bot improvement.",
    "Some duel rows also occur in games; do not add tables without joining and deduplicating.",
    "No source backup or website file is modified, and no live database is contacted."
]
report["input_sha256"] = {name: hashlib.sha256((BACKUP / (name + ".json")).read_bytes()).hexdigest()
                          for name in ("games", "guest_games", "duel_games", "duels", "duel_hands")}
Path(__file__).with_name("human_data_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report, indent=2))
