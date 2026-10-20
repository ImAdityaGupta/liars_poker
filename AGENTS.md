# Agent notes

Before any Vast.ai or SSH operation, read `REMOTE_EXPERIMENTS.md`, especially its Windows/PowerShell troubleshooting section. The VM is not down merely because sandboxed commands cannot read `~/.ssh` or `~/.config/vastai`. Use escalated commands, the explicit local `arena_key`, and the current direct SSH endpoint. Do not print credentials. Confirm what is running before copying code or launching another job.

From PowerShell, prefer checked-in test scripts over `python -c` with nested quotes; those quotes have repeatedly been stripped or misparsed. Treat a command's exit code and stderr separately from the VM's actual health.

This repository can have many uncommitted experiment changes. Inspect `git status --short`, preserve unrelated work, and sync only the code required by the current experiment. Do not destroy rented instances without explicit user permission.
