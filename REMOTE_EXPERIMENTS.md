# Running experiments on rented machines

**Rho disk wait cleared, 27 October:** User approved deleting only the older
M01-M09 solver `checkpoint.pt` files and Q01-Q08 plus Q smoke `checkpoint.pt`
files. **18 files / 8.66 GiB** removed; free space rose from **4.18 to 12.85 GiB**.
All playable snapshots/logs, M10 and Q09 checkpoints, and current rho inputs are
preserved. Existing runner **1140224** automatically left its 8.36 GiB storage
gate and launched **rho01 CFR, 2,000 updates**, child PID **1172321**. No duplicate
runner or manual restart. Exact deletion audit:
`artifacts/cfr69_rho_meta_20261026/approved_mq_checkpoint_cleanup_20261027.json`
on the VM; local copy under `artifacts/cfr69_rho_maintenance_20261027/`.
Dashboard: **http://localhost:18801**.

**Mu destroyed; rho dashboard restored, 27 October:** With explicit user
approval, **57859537** was destroyed and verified absent from a fresh Vast
listing. **55757575 is the sole remaining instance and continues rho training.**
Its dashboard server was healthy; the missing local tunnel was restored using
`scripts/tunnel_cfr69_rho_dashboard.ps1` (hidden helper PID **26276**).
**http://localhost:18801** returns live data. Training was not restarted or
modified. Mu's verified 366 MiB laptop archive remains intact; unarchived
continuation columns and older checkpoints are now gone with the VM. Future
meta iterations require rebuilding those columns. Evidence: the archive folder's
`destruction.json` and `instances_after_destruction.json`. Earlier stop/storage
notes below are historical.

**Mu GPU released, 27 October:** With user authorization, instance **57859537**
was **stopped** and verified `actual_status: exited`; it was not destroyed.
Original rho instance **55757575** remains running and advancing. Mu dashboard
18802 is now offline intentionally. The full remote mu run is retained on disk.

The corrected laptop backup is
`artifacts/cfr69_mu_archive_20261027/mu_snapshots_logs_resume.tar.zst`:
**383,435,874 bytes / 365.67 MiB**, SHA-256
`42707efd55d50a01db08604a067fa7ddb70272e162a3fa273b0fe2e2477f1da7`.
It contains final mu01-mu12 snapshots, latest mu12 checkpoint (4k), logs/results,
small metadata and the required S suffix. It stays compressed: **do not bulk
extract or load the checkpoint on the laptop**. An initial overbroad archival
attempt caused memory pressure; its local archive and partial extraction were
removed after the compact backup verified. No remote artifacts were deleted.
Continuation tables and older checkpoints remain on the stopped VM; advancing
meta iterations requires those columns or rebuilding them. Storage charges
continue while the instance exists. Recovery details, checksum verification and
stop evidence are in the backup folder. Earlier mu running notes are historical.

**18e instance destroyed, 27 October 03:52 UTC:** With explicit user approval,
**57888713** was destroyed and verified absent from a fresh Vast listing.
The verified laptop backup is `artifacts/cfr18e_archive_20261027/`; deletion
confirmation is `destruction.json` there. **55757575 and 57859537 remain**;
neither was changed. The old 18e SSH endpoint and dashboard 18804 are retired.
The archival and launch notes below are historical.

**18e paused for archival, 27 October:** User requested pausing ramp8m and
downloading its best O4, resumable checkpoint and logs in preparation for
destroying **57888713**. Clean pause: **19,767 updates / 172.2126 training
minutes**; trainer, fitter and evaluator exited. Best O4 is **0135m**, update
**17,989**, exact exploitability **0.001080280395158395**. The newer rolling
checkpoint restores successfully and has both 8M reservoirs, with no pending
shared-memory refit. Full archive is **359,564,543 bytes**, SHA-256
`5d0ef12fc3e0b0e0513f27d7d80d6a0d5ef790da9a238892073af5437175811b`.
Local destination: `artifacts/cfr18e_archive_20261027/`; **transfer and extraction
verified**: archive SHA-256, all 200 manifest-listed file hashes, and a local
load/action query of the best O4 passed. The 201st archived file is the manifest
itself. Evidence: `local_verification.json`. Resume steps
are in its README. The instance was subsequently destroyed with explicit
approval; see the verified destruction record above. Other VMs are unchanged.

**Mu schedule update, 27 October:** User requested 4,000 CFR+ updates for future
mu rounds. On **57859537**, mu07's 2k solve was already complete; the runner
paused after its evaluation and resumed with `solve_schedule.json` applying
**4k from mu08 onward** (`2x1000,3x3000`, batch 32,768). Completed mu01–mu07
remain at 2k. Future final policies/responders use `snapshot_04000`.
Dashboard **18802** now resolves targets dynamically. Rho stays at 2k.
See the mu experiment's schedule-increase section and per-round `solve_plan.json`.

**Latest handoff, 27 October:** User accepted the M10 fixed-target result and
ended the remaining B/S evaluation queue. On original trainer **55757575**,
the scoped stop ended queue PID 1136018 and its workers; all M10 results and
9,101 partial B roots are preserved. **Rho is resumed**, PID **1140224**,
stage `column_b`, from 380,352 saved histories; verified advancing at
382,240/864,501, original eight-worker configuration. Dashboard **localhost:18801**.
Fixed-target dashboard 18803 remains available with status `stopped`.
See `user_finish_handoff.json` and `rho_resume.json` in
`artifacts/cfr69_two_reply_attack_20261026` and the M10 results/handoff sections
in its experiment report. Mu and 18e are untouched. Earlier pause/run notes
below are historical.

**18e ramp8m, 27 October:** New authorized RTX 5090 instance **57888713**,
**$0.68333/hour**, 150 GB disk, about 64 GB RAM, 24 allocated CPU threads.
Direct SSH **122.117.118.68:35153**, key `~/.ssh/arena_key`, workspace
`/root/liars_poker`, Python `/venv/main/bin/python`. Dedicated run
`artifacts/cfr18e_ramp8m_20261027`; dashboard **localhost:18804**; tmux
`cfr18e_ramp8m` and `cfr18e_dashboard`. Read `supervisor.json` and train/fit/eval
logs before launching anything. The recipe uses CPU tabular updates and GPU O4
refits, 20 measured training hours, full exact exploitability after snapshots.
Local tunnel `scripts/tunnel_cfr18e_ramp8m.ps1`. Existing 69-claim VMs are untouched.
See `docs/experiments/18_claim/2026-10-27_00-12-00_18e_ramp8m.md` for checks and launch state.
Do not stop or destroy this VM without permission.

**Latest task, 26 October evening:** User authorized pausing rho to evaluate
two optimized P2 decisions against M10+B, B and S1. Rho is paused with
380,352/864,501 B-column histories saved. On original trainer **55757575**,
`artifacts/cfr69_two_reply_attack_20261026` is running in tmux `cfr69_two_reply`;
dashboard **localhost:18803**, hidden local tunnel PID **32580**. Eight workers,
64 range samples/action, then 65,536 paired evaluation games. Queue automatically
resumes rho after all three targets (or a caught failure). Read both status files
before starting anything else. Mu continues on **57859537**. Neither VM was stopped.
See `docs/experiments/69_claim/2026-10-26_22-14-19_69_claim_two_optimized_p2_decisions.md`.

**Attacker speed update:** Exact certain-CALL and terminal-node shortcuts are
enabled in the queue (`config.json: exact_shortcuts=true`). The scoped restart
preserved **13,682 M10 roots**; new queue PID **1136018** was verified progressing
at 13,732 roots. Rho stays paused, mu is unaffected. Checks across M10/B/S passed;
details and timings are in the experiment report and `shortcut_checks.json`.

**Latest state, 26 October cleanup:** The user explicitly authorized destroying
all old benchmark instances while preserving trainer **55757575**. Instances
**57851016**, **57850939**, and **57856782** are now destroyed and absent from
the fresh Vast listing. Their small result archives remain local. Older notes
below describe their historical endpoints, not live machines.

Newly authorized lower-cost candidate: **57859537**, RTX 5090, Ryzen 5950X,
32 effective CPU threads, 64 GB RAM, **150 GB disk**, **$0.56167/hour**.
Its acceptance benchmark is complete: **36.92 histories/s** versus the original's
39.00 on the matched window, about 10% more cost per history. Direct SSH is
**115.79.58.131:25028**. **Mu is now running**, launched 26 October at 20:23 UTC
with explicit user approval. Workspace `/root/liars_poker`, Python
`/venv/main/bin/python`, run `artifacts/cfr69_mu_meta_20261026`, tmux `cfr69_mu`.
First stage is D1(S1)'s full three-claim column, then the optimized-first-response
baseline, B/J/full-S2 columns, and automatic mu01/mu02/... menu expansion.
Dashboard **http://localhost:18802**, tmux `cfr69_mu_dashboard`; local hidden
tunnel PID **35156**, `scripts/tunnel_cfr69_mu_dashboard.ps1`. Checks passed;
initial production check showed 224/52,394 histories and 83% GPU utilization.
See `docs/experiments/69_claim/2026-10-26_20-20-33_69_claim_mu_frozen_hybrid_suffix.md`.
Do not destroy trainer **55757575**.
Provisioning/benchmark automation has completed (former local Python PID
**28928**, `scripts/provision_cfr69_value_benchmark.py`). Read
`artifacts/cfr69_machine_bench_20261026/value5090/status.json` and `provision.log`
before attempting manual setup or launching work. It waited for provider startup,
copies the frozen bundle directly from the trainer, validates its checksum,
runs the bounded benchmark, and copies results back. It never rents, stops or
destroys an instance. Do not deploy a competing benchmark while it is active.

## 26 October: bounded rho machine comparison

The existing 5090 instance **55757575**, direct SSH `175.155.64.241:19239`,
continues rho at `/root/liars_poker/artifacts/cfr69_rho_meta_20261026`.
It was not paused or benchmarked separately for this comparison.

Two additional benchmark instances were **stopped with explicit user approval**
after their results were saved; Vast reports `exited`:

- **57851016**, RTX 3090, direct SSH `222.230.13.166:55164`, $0.30778/hour.
- **57850939**, RTX 6000D, direct SSH `93.91.156.93:44060`, $1.39222/hour.

Both use `/root/liars_poker` and `/venv/main/bin/python`. Results are under
`artifacts/cfr69_machine_benchmark`; small evidence archives are copied locally
to `artifacts/cfr69_machine_bench_20261026/{3090,6000d}`. The optimized mu builder
is checked on these workers; it has not been copied over the active 5090
builder. No permanent evaluator or new full-column job was launched there.
Keep following the user's instruction to obtain permission before stopping or
destroying rented instances. See the
[comparison report](docs/experiments/69_claim/2026-10-26_18-00-00_69_claim_mu_port_and_machine_benchmarks.md)
before assigning work; this 6000D did not outperform the existing 5090 on the
matched continuation workload.

Follow-up candidate **57856782** is a second RTX 5090 with Ryzen 9950X,
32 effective CPU threads, about 190 GB RAM and 150 GB disk, at **$0.92167/hour**.
Direct SSH is `222.230.13.166:58509`; workspace `/root/liars_poker`, Python
`/venv/main/bin/python`. Its short rho benchmark is complete; no long mu run has been
assigned. The user questioned the 71% premium over the original 5090; measure
cost per completed history before recommending long use. The first attempted
7950X offer was unavailable and created no instance. Check current Vast state
if this endpoint stops working.
Measured throughput was 39.15 histories/s versus the original's 39.00 on the
same 2,048-history completion window. It did not justify the 71% price premium.
Results are saved locally in `artifacts/cfr69_machine_bench_20261026/5090_records.tar.gz`.
It is idle, with a stop-permission question pending; do not infer permission
from the earlier approval for the 3090 and 6000D.

**Agent access:** Read this file before diagnosing a VM. The SSH key lives outside
the workspace, so a sandboxed shell can report `Permission denied` even when the
VM is healthy. Use the documented key and current direct SSH address with an
escalated `exec_command`; do not treat that sandbox denial as a remote outage.

## Windows/PowerShell failure checklist (13 October 2026)

These failures recurred during the 30-claim sparse-selection launch. Check this
list **before** diagnosing a VM or retrying a command repeatedly:

1. `vastai` can fail in the workspace sandbox with `FileExistsError` on
   `C:\Users\adidh\.config\vastai`, and reading `~/.ssh/config` can return
   `Access is denied`. This is local sandbox isolation, **not** a Vast or VM
   outage. Run the needed status or SSH command with `require_escalated`. Never
   display the API key or private-key contents.
2. `vastai show instances --raw | ConvertFrom-Json` returns a **top-level array**
   in this CLI version. Do not use `Select-Object -ExpandProperty instances`.
   Select non-secret fields directly: `id,actual_status,label,gpu_name,dph_total,ssh_host,ssh_port`.
3. Direct SSH may reject the default key even when the VM is healthy. Pass
   `-i "$HOME/.ssh/arena_key" -o BatchMode=yes` explicitly, using the current
   host and port from Vast. A successful SSH connection with a remote shell
   syntax error proves authentication worked; fix the command, not the key.
4. PowerShell quoting has broken both local and SSH-remote `python -c` commands,
   and stripped parentheses from remote regex one-liners. Prefer a checked-in
   test script or a tiny transferred script. Use simple remote checks such as
   `pgrep -af python` rather than nested shell quoting.
5. `scp -r` of hundreds of tiny source files was extremely slow. Bundle only
   required source directories into a compressed archive under ignored
   `artifacts/`, `scp` that **one file**, verify its hash, then extract on the VM.
   Do not package `.venv`, `artifacts`, SSH keys, or the whole Git tree.
6. Do not assume the VM's Python lives in `/root/liars_poker/.venv`. Check the
   actual interpreter first; the 13 October 5090 had `/venv/main/bin/python`
   with PyTorch installed. Test imports and one small real traversal before
   launching a long run. Training may write `training.jsonl` for minutes before
   its first `train.log` line; inspect both and the GPU process before calling
   it stalled.
   When a Python orchestrator launches a shell training script, explicitly set
   its child environment's `PYTHON` to `sys.executable`. Starting the orchestrator
   with `/venv/main/bin/python` does not put `python` on the shell's PATH. Report
   a failed child launch as failed on the dashboard; a pre-launch running status
   or an existing tmux session does not prove training started.
7. `show instances` may list a proxy SSH host and port that refuse connections
   while the instance is healthy. Get the current **direct** address with
   `vastai ssh-url INSTANCE_ID` and use that host and port with `arena_key`.
   The 13 October LR pilot connected this way after its proxy port refused.
8. Automatic approval review can exhaust Codex usage even when Vast is healthy.
   A review-quota failure means the attempted command was not executed. Do not
   keep renting or retrying commands; stop idle rentals through the authorized
   interface, then resume with available approvals or user-reviewed access.
9. A dedicated VM-to-VM public key appended only to the evaluator container's
   `authorized_keys` may still be rejected by Vast's SSH gateway. Attach the
   **public** key to the evaluator instance. The current CLI's `vastai attach ssh`
   accepts the public-key text as its argument, **not a filename**; read the `.pub`
   file and pass its contents through a subprocess argument list. Test from the
   trainer. Never transfer its private key
   to the laptop or evaluator.

**Large checkpoint transfers (14 October):** VM-to-VM SCP reached only about
340 MiB in 15 minutes for a 2.1 GiB archive. Do not apply a fixed 900-second
wall timeout and restart the copy from zero. Use resumable rsync
`--partial --append-verify --timeout=120` (inactivity timeout), SSH keepalives,
and SHA-256 verification before removing the redundant source. Show archival
waiting separately from training failure; small policy transfers succeeding
does not establish that multi-GiB checkpoint transfers will finish quickly.
The 15 October policy publisher also stalled: a 34 MB VM-to-VM policy bundle
could not finish within its 180-second SCP timeout, so no new depth-one results
reached the dashboard. It now uses resumable rsync with a longer wall timeout;
check `publisher_status.json` and the evaluator's `incoming/` directory before
assuming that evaluation itself has stopped.
For the current 18-arm allocation screen, **checkpoint offloading is disabled**.
Keep rolling checkpoints on the trainer; transfer only O4 policies/metadata.
The second 69-claim screen (instance `55946349`, direct SSH
`38.64.63.175:23273`, 150 GB disk, approximately $0.6472/hour at rental) starts
ten new arms from scratch. It uses `/root/.ssh/cfr69_screen_publish` locally
on that VM to publish small policies to the evaluator and rsync only logs/status
to the original trainer. Do not copy its private key or offload checkpoints.
Both screens appear on the original trainer's port 18783 dashboard, with a screen
selector. For live Vast JSON, Python `json.loads` plus explicit array/object
handling avoids PowerShell's occasional array-as-one-object projection (all-null
selected fields); an all-null projection is not a failed API request.
The user approved deleting the eight old L/prefix/E rolling checkpoints and
smoke checkpoint files to free local disk, while preserving policies and logs.

This is the operating procedure for an agent working from the local `liars_poker`
checkout. The laptop is the source of truth for code and durable results. A rented
Vast.ai instance is temporary compute, even when its disk survives a stop.

**End-of-cycle rule:** after the requested experiment has finished and its results
have been copied and checked locally, **stop the instance** and report its ID and
status. Never destroy an instance unless the user explicitly asks to destroy it.
Stopping preserves its disk but continues storage charges; restarting may have to
wait for the GPU to become available. Destroying permanently deletes its data.
See [Vast's instance guide](https://docs.vast.ai/guides/instances/manage-instances).

## 1. Define the run before renting

Record the game spec, hypothesis, code revision, trainer settings, seeds, duration
or stopping rule, expected RAM/VRAM/disk needs, evaluation method, output path,
checkpoint interval, and maximum hourly rate. Decide what constitutes a short
smoke test and what files must come home. Check `git status --short`: uncommitted
and untracked code will not appear in a remote Git clone.

Inspect current offers and their **total** hourly price at the intended disk size.
For example, on the laptop:

```powershell
vastai search offers 'cpu_cores_effective>=64 cpu_ram>=120 rentable=true reliability>=0.98 dph_total<=1.0' --storage 50 --raw
```

Choose an on-demand offer unless the user wants an interruptible run. Compare CPU
model, RAM, GPU and VRAM, reliability, direct SSH, disk, network, and price. Check
the account balance. Offer IDs and prices change, so search again immediately
before creation. Disk is set when the instance is created. The CLI's
[`create instance` reference](https://github.com/vast-ai/vast-cli/blob/master/vastai/SKILL.md)
lists the supported flags.

## 2. Authenticate and create

The user creates the API key in the Vast console and stores it locally with
`vastai set api-key`; never ask them to paste it into chat or put it in this repo.
Use `vastai show user` to check access. Ensure a local SSH **public** key is
registered before renting. Keep private keys on the laptop.

```powershell
$created = vastai create instance OFFER_ID --image vastai/pytorch:@vastai-automatic-tag --disk 50 --ssh --direct --cancel-unavail --label liars-poker-experiment --raw | ConvertFrom-Json
$created | Select-Object success,new_contract
```

Replace `OFFER_ID` with a freshly checked offer. **Do not print the raw creation
response:** it can contain an `instance_api_key`. Similarly, `vastai show ssh-keys
--raw` can contain private-key fields. Filter to the specific non-secret fields
needed for a check. Do not place API keys in shell history, logs, or experiment
manifests.

Keep the returned instance ID. Poll `vastai show instance INSTANCE_ID` until it
is running, then verify the actual rate and hardware. Obtain its SSH URL with
`vastai ssh-url INSTANCE_ID`. If the registered key is rejected, attach the
local `.pub` key by passing its public-key text to `vastai attach ssh` and retry
after a short delay. Vast may provide both proxy and direct SSH addresses; the
direct address is preferable for large copies and can change.

## 3. Transfer exact code and set up Python

Prefer a committed revision. Record `git rev-parse HEAD` in the run manifest. A
remote clone/pull is convenient **only if it can fetch that revision**; a private
repository needs a narrowly scoped deploy credential. Do not copy a personal
GitHub private key to a rental. Alternatively, package the local source and send
it over SSH, recording the archive hash. This is necessary when work is still
uncommitted. A source archive is a one-time copy: later edits in VS Code on the
VM or on the laptop do not synchronize automatically. Avoid uploading `.venv`,
all of `artifacts`, local credentials, or unrelated files.

On the machine, extract to `/root/liars_poker`, create an isolated environment,
install project requirements, and verify imports. The current machine uses
`/root/liars_poker/.venv/bin/python`; the repository's `requirements.txt` covers
the project packages. Check `torch.cuda.is_available()` and run a tiny operation
on CUDA if GPU work is intended. Also run one tiny project iteration through the
selected traversal path before starting an expensive run. A rented image's name
does not guarantee that its Python environment has PyTorch installed.

## 4. Launch and monitor

Create the run directory **before** piping output to `tee`:

```bash
cd /root/liars_poker
mkdir -p artifacts/RUN_NAME
tmux new -s RUN_NAME
set -o pipefail
.venv/bin/python -u scripts/EXPERIMENT.py --output-root artifacts/RUN_NAME 2>&1 | tee -a artifacts/RUN_NAME/train.log
```

Detach from `tmux` with `Ctrl-b`, then `d`. Reattach with `tmux attach -t RUN_NAME`.
For the 18-claim **CPU** runner, prefix the Python command with
`CUDA_VISIBLE_DEVICES=""`; it intentionally refuses to run when CUDA is visible.
Set each process's PyTorch/BLAS thread count when running several CPU arms in
parallel so their total does not oversubscribe the machine. GPU arms should be
profiled for VRAM before parallel execution.

Use the script's real checkpoint/resume options. Save policies, metrics, and
checkpoints during the run, not only at the end. A `tmux` process survives an SSH
disconnect, **not a host or container restart**. After a restart, inspect the
last valid checkpoint and logs and resume from them. Check progress, disk space,
memory, GPU use, and the account's ongoing cost periodically. Never infer that
the job is healthy solely because the instance says `running`.

## 5. Retrieve and verify results

Copy run logs, manifests, evaluation tables, figures, snapshots, and any
checkpoints needed for future continuation to a local `artifacts` directory.
Use `scp`/`rsync` over direct SSH for large transfers, or `vastai copy`:

```text
vastai copy INSTANCE_ID:/root/liars_poker/artifacts/RUN_NAME/ local:artifacts/RUN_NAME/
```

The [Vast data-movement guide](https://docs.vast.ai/guides/instances/storage/data-movement)
describes these options and notes that proxy SSH can be slow for large copies.
Compare file counts/sizes and open the summaries and plots locally. For a long
run, copy important outputs periodically so a host failure does not lose the
entire experiment. Record the instance ID, code revision/archive hash, command,
package versions, machine details, and any interruptions in the run manifest.

Keep large model files and raw logs under ignored `artifacts/`. Commit curated
experiment documents, small data extracts, and figures under `docs/` when they
are ready for review. Git is for source and reproducible explanations, not a
replacement for artifact storage.

## 6. End the cycle: stop, then report

After verifying the local copy, stop the rental and check its status:

```text
vastai stop instance INSTANCE_ID
vastai show instance INSTANCE_ID
```

Report what completed, where local results live, the checkpoint to resume from,
the instance ID, and whether it is stopped. Storage charges continue while it
exists. **Do not call `vastai destroy instance` without the user's explicit
instruction to destroy that instance.** If a run fails before results can be
retrieved, preserve its files by stopping it and report the recovery path.

Current example (September 2026): instance `53176196` is the 50 GB EPYC 7763 /
RTX 4060 Ti 16 GB rental. Its proxy SSH host is `ssh9.vast.ai:16196`, using the
local `arena_key`. Its price was about `$0.4006/hour` when checked; recheck its
status and rate rather than treating these details as permanent.
