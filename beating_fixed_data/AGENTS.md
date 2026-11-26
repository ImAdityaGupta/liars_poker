# Scope for opponent exploitation research

- Keep work on exploiting human players in `beating_fixed_data/`, including scripts, notes, downloads, models, logs, caches, and test artifacts. Import existing repository code without modifying it for this work.
- The website repository `C:/Users/adidh/personal-site/projects` and local `C:/Users/adidh/Documents/bluffy-backups` are read-only. Do not edit backups or make live website/database changes.
- Preserve unrelated uncommitted experiments. Do not move files merely because they are untracked; only move artifacts known to belong to this investigation.
- Multiplayer design is out of scope for this investigation.
- Keep the reference bot frozen and distinguish policy distance, empirical attacker performance, and certified worst-case value. An approximate attack is not an exploitability upper bound.
- Keep raw player identities, credentials, and raw backup copies out of reports and commits. The audit output is aggregate only.
- Run Python with `-B` so imports do not create caches outside this directory. PDF dependencies in `_vendor/` are isolated inspection dependencies, not a change to the repository environment.
- Follow the repository's existing remote-experiment instructions before any SSH or Vast.ai operation. This research review requires neither.
