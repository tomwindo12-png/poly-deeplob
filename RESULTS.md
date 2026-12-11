# Results and Evaluation Scope

The tables below describe **separate saved experiments**. They should not be pooled into a single model leaderboard. All reported directions concern the selected contract token rather than BTC or market settlement.

## Historical DeepLOB experiment

The featured task predicts the UP token's mid-price movement over **1, 2, 3, 5, and 10 seconds**. Labels use an **absolute threshold of 0.025 contract-price units**: beyond +0.025 is `UP`, below −0.025 is `DOWN`, and otherwise `FLAT`. This is a 2.5-cent change, not a 2.5% relative return.

The saved October 3, 2026 evaluation contains **432,882 overlapping windows across 206 markets**. Checkpoint selection used validation performance. The evaluation day was reused across experiments and is not an untouched final holdout.

| Horizon | Model accuracy | Always-FLAT accuracy | Model macro-F1 | Always-FLAT macro-F1 |
|---|---:|---:|---:|---:|
| 1 s | 92.47% | 92.39% | 0.4301 | 0.3201 |
| 2 s | 85.97% | 85.84% | 0.4175 | 0.3079 |
| 3 s | 80.33% | 80.37% | 0.4256 | 0.2971 |
| 5 s | 71.23% | 71.58% | 0.4485 | 0.2781 |
| 10 s | 58.85% | 57.09% | 0.5171 | 0.2423 |

At 1 second, the accuracy improvement is only **0.085 percentage points**. At 3 and 5 seconds, model accuracy is below the baseline. Macro-F1 gives equal weight to the three classes and exposes a different aspect of the result.

![Historical 10-second confusion matrix](assets/confusion_matrix_10s.png)

Rows are actual classes and columns are predictions, ordered `DOWN`, `FLAT`, `UP`. Substantial directional errors remain. Data: [historical summary](data/historical_summary.csv), [10-second confusion matrix](data/historical_confusion_10s.csv), and [saved loss history](data/loss_history.csv).

## Saved DeepLOB live snapshot

This October 7, 2026 snapshot uses an **absolute threshold of 0.005** and the same five second-based horizons. It is a different task from the historical example above. Models A, B, and C are anonymous checkpoint labels, not rankings.

The paired score uses **435 identical endpoints per model/horizon across four markets**. Predictions must have a valid eligible outcome and confirmed durable publication strictly before the native target. A common coverage requirement extends through the maximum horizon even for the shorter outputs. Pending or excluded rows are not counted as wrong classifications.

| Horizon | Model A accuracy / macro-F1 | Model B accuracy / macro-F1 | Model C accuracy / macro-F1 |
|---|---:|---:|---:|
| 1 s | 71.95% / 0.5767 | 72.41% / 0.6108 | 73.56% / 0.6021 |
| 2 s | 60.00% / 0.5347 | 60.23% / 0.5392 | 63.22% / 0.5651 |
| 3 s | 52.64% / 0.4996 | 55.86% / 0.5359 | 56.78% / 0.5476 |
| 5 s | 54.02% / 0.5230 | 55.86% / 0.5443 | 55.40% / 0.5414 |
| 10 s | 58.62% / 0.4963 | 56.78% / 0.4549 | 59.54% / 0.4862 |

Ten-second class precision/recall on those same paired endpoints:

| Model | DOWN precision | DOWN recall | UP precision | UP recall |
|---|---:|---:|---:|---:|
| A | 55.95% | 71.21% | 69.30% | 66.82% |
| B | 58.55% | 67.42% | 66.38% | 69.06% |
| C | 60.51% | 71.97% | 67.67% | 70.40% |

At 10 seconds, class support is **132 DOWN / 80 FLAT / 223 UP**. Always-FLAT accuracy is **18.39%**; the declared TRAIN-majority baseline gives **51.26%**. Model C has the highest accuracy, while Model A has the highest macro-F1. Four correlated markets do not establish a generally best model.

![Three-class precision and recall for all three models on shared live endpoints](assets/live_class_metrics.png)

The native per-model eligible cohorts contain 455–459 endpoints, about **14% of written predictions**, under the export's coverage and eligibility policy. That fraction is scoring coverage, not accuracy or the fraction of the whole market observed. The snapshot was exported during an active session and excludes later records. Its declared out-of-sample status describes local provenance checks, not independent proof that the data was never viewed elsewhere.

Input-to-durable-publication delay in this CPU snapshot has medians of 194–198 ms and p95 values of 360–364 ms. This broader clock includes inference and queueing; the shorter post-inference handoff clock is not total inference latency.

![DeepLOB native scoring coverage and input-to-publication delay](assets/evaluation_coverage.png)

Data: [paired DeepLOB class and aggregate metrics](data/live_deeplob_paired.csv) and [DeepLOB native coverage and timing](data/live_coverage.csv).

## TLOB live evidence: a different task

TLOB predicts **smoothed relative token-price returns** at horizons measured in changed order-book updates. An update-count horizon is not a fixed number of milliseconds or seconds. Its thresholds differ by native task, so these results cannot rank TLOB against the DeepLOB tables above.

Seven checkpoints appear in the same saved October 7 live snapshot. Variant 1 and Variant 2 are anonymous labels within each compatible task. The native results below use each checkpoint's own scored cohort and must not be used directly to rank variants.

| Horizon, updates | Variant | Native scored rows | Native accuracy | Always-FLAT accuracy | Native macro-F1 |
|---|---|---:|---:|---:|---:|
| 10 | 1 | 45 | 97.78% | 93.33% | 0.5961 |
| 10 | 2 | 38 | 97.37% | 94.74% | 0.5510 |
| 20 | 1 | 149 | 95.97% | 92.62% | 0.7536 |
| 20 | 2 | 160 | 96.25% | 95.63% | 0.6279 |
| 50 | 1 | 605 | 92.56% | 91.40% | 0.5727 |
| 50 | 2 | 604 | 93.05% | 91.39% | 0.5732 |
| 100 | 2 | 1,308 | 88.61% | 86.24% | 0.5866 |

Compatible paired comparisons use 24 shared endpoints at 10 updates, 87 at 20 updates, and 521 at 50 updates. At 50 updates, Variants 1 and 2 reach **93.09% / 0.5822** and **93.47% / 0.5918** accuracy/macro-F1 respectively, versus 91.75% always-FLAT accuracy. There is no paired peer for the 100-update checkpoint.

The paired 10-update cohort contains only **2 DOWN / 22 FLAT / 0 UP** examples. Both variants get 23 of 24 correct; always-FLAT gets 22 correct. The exported three-class macro-F1 assigns zero to unsupported classes. High accuracy on such an imbalanced, selected cohort is not strong evidence of directional skill.

Native scoring coverage ranges from approximately **1.55% to 53.37% of written predictions** across these tasks. Many short update-count targets arrive before publication. Timeliness selection and task differences must remain visible beside the accuracy. Data: [TLOB live aggregates and native coverage](data/live_tlob_summary.csv) and [compatible paired comparisons](data/live_tlob_paired.csv).

![TLOB aggregate evaluation evidence with task and cohort distinctions](assets/tlob_evaluation.png)

## Two locally paced CPU probe batches

Each batch evaluated short recorded prefixes from **one source market**, rather than a complete live-network session. The historical source had already been used in development. The later source passed recorded checks against declared local development inputs; this is not proof of an untouched holdout. All results are partial, input-limited measurements.

The probe checkpoints form a separate collection. A matching horizon does not imply that the probe and live snapshot used the same checkpoint.

The table reports the **static resolved cohort**, regardless of simulated timeliness. Each horizon has its own task and eligible denominator.

| Horizon, updates | Historical rows | Historical accuracy / macro-F1 | Later rows | Later accuracy / macro-F1 |
|---|---:|---:|---:|---:|
| 10 | 528 | 97.16% / 0.7442 | 266 | 90.60% / 0.7882 |
| 20 | 525 | 94.67% / 0.6335 | 266 | 89.47% / 0.8057 |
| 50 | 506 | 89.33% / 0.5521 | 266 | 82.33% / 0.7334 |
| 100 | 513 | 81.87% / 0.5191 | 264* | 77.27% / 0.7207 |
| 800 | 489 | 52.35% / 0.2563 | 250 | 33.60% / 0.3024 |
| 1,200 | 485 | 56.29% / 0.2883 | 243 | 37.04% / 0.3420 |
| 1,900 | 445 | 41.57% / 0.2267 | 223 | 34.08% / 0.3374 |
| 3,500 | 373 | 67.83% / 0.3918 | 182 | 13.19% / 0.1271 |

**100-update footnote:** the later source record remains intermediate, with 264 resolved outcomes and two pending outcomes excluded. It is not a clean finalized probe.

Each batch also has a **simulated-on-time subset** of the static predictions. These cohorts overlap and their counts must not be added. For the later 10-update task, only 17 of 266 predictions are simulated on time: 94.12% accuracy on 6.39% availability. The observed target's median duration is 19.5 ms, while measured median local availability lag is 100 ms.

Local availability lag includes local data handling, queueing, inference, and publication. It is not a pure neural-network forward-pass time, and these probes omit network transit. The live export's shorter result-handoff interval also begins after inference and must not be advertised as total latency.

The probe aggregate table retains baselines as well: for example, the later 3,500-update model's 13.19% accuracy is far below the declared TRAIN-majority baseline's **72.53%**. Beating an always-FLAT baseline alone is insufficient. Data: [probe aggregate results](data/tlob_probe_summary.csv).

## Supported conclusion

The evidence demonstrates a forecasting research workflow and evaluation discipline, with mixed predictive results and operational limits. Reused historical evaluation, correlated windows, four-market live concentration, and partial single-market probes constrain generalization claims. Original processed historical datasets are currently unavailable, and historical weights are not distributed. The synthetic demonstration trains and reloads the exported model implementation using newly generated windows; it does not rerun these historical experiments. No table here establishes executable trading profitability.

The public model-stage code and synthetic demo are separate from the aggregate evidence above. Underlying prediction journals remain private, so the public snapshot does not independently reconstruct the live eligibility decisions or shared-endpoint membership.
