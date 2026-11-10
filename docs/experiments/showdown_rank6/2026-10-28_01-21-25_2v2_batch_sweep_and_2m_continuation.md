# 2v2 batch sweep and continuous 2M-edge training

The user requested a traversal batch sweep followed by continuation of the current neural 2v2 policy at 2 million intended edges per update, with O4 and evaluation every 500 million intended edges. Hybrid work is deferred.

## Measured sweep

Every setting reloaded the same update-4,000 checkpoint, used 11,000 roots per seat (about 2.01M sampled edges/update), and ran three warmup plus twenty measured updates. Q recording was enabled and scaled with traversal batch size. Regret and strategy fitting, replay insertion, full network widths and existing replay buffers were retained. Batch changes alter sampled trajectories, so the comparison reports actual edges/second. Timing excludes checkpoint restoration, periodic Q refitting, O4 and evaluation.

| Roots per traversal batch | Median seconds/update | Million edges/second | Peak allocated GPU GiB |
|---:|---:|---:|---:|
| 512 | 1.916 | 1.049 | 10.50 |
| 1,024 | 1.343 | 1.498 | 10.99 |
| 2,048 | 0.961 | 2.088 | 11.97 |
| 4,096 | 0.847 | 2.380 | 13.95 |
| **8,192** | **0.813** | **2.476** | **17.86** |

Selected **8,192**, about **2.36x** the measured throughput of 512. The gain over 4,096 is only about 4%; these are short performance measurements rather than a training-quality comparison. The 8,192 run logged one allocator allocation-failure warning, recovered automatically, and completed every measured update without a raised OOM. Its reported peak is allocated tensor memory; allocator reservation can be higher. Monitor production for allocator pressure; 4,096 is the measured fallback.

The first two harness attempts failed because they omitted production setup for the Q reference batch and Q-record collector. They produced no valid timing results and did not modify the source checkpoint. The corrected harness initializes both. All five successful result files are saved locally and remotely under `artifacts/showdown_rank6_batch_sweep_2m_20261028/`.

## Continuation

- Source: `artifacts/showdown_rank6_2v2_1m_20261028`, completed update 4,000; final sampled D1 gap about 0.006609.
- Destination: `artifacts/showdown_rank6_2v2_2m_20261028`, VM 58022207.
- Config: `configs/neural_cfr_plus/showdown_rank6_2v2_2m.json`.
- 2,000,000 intended edges/update; actual root count remains controller-adjusted.
- Runtime traversal batch override 8,192. Config/reference batch remains 512 for the existing Q-record-density convention.
- O4 5,000 steps/player and 1,048,576 evaluation games/seat at updates **4,250, 4,500, 4,750, ...**.
- Continuous publication loop, retaining the existing PAUSE mechanism; no fixed final publication.
- Unchanged 24 regret/6 average fit steps per update, fixed regret LR 0.001, unit regret-record weights, and full/8/8 action schedule.

Launch: `scripts/start_showdown_rank6_2v2_2m.sh 8192`; tmux `showdown_r6_2v2_2m`. The checkpoint fork changes the intended edge budget and publication/Q cadence while retaining learned state. Benchmark updates are discarded.

The inherited early snapshot at update 250 was disabled in this continuation config: the regular cadence is now 250, and the settings validator correctly requires an optional early snapshot to be strictly earlier. The initial launch exited before loading state; the corrected launch started at 01:23:18 UTC.

The dashboard remains [localhost:18804](http://localhost:18804), now showing this continuation plus both earlier training segments. Monitor history follows saved checkpoint ancestry. Python compile checks, the monitor backend tests and JavaScript chart rendering checks passed.

Production verified at update **4,020**, traversal batch **8,192**, controller target **2,000,000**, latest actual sampled edges **2,021,233**. The stage had no error, all nine historical scores were visible, and one live GPU-utilization sample was 72% (not a time-average claim).
