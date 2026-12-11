# Engineering Decisions and Lessons

## 1. Start with the prediction contract

A useful forecasting system needs an unambiguous question before a model. Here, DeepLOB predictions concern movement in a selected contract token's observed mid-price over a short future time interval. They do not estimate the probability that BTC rises or that a five-minute market resolves UP.

That distinction affects labeling, interpretation, and evaluation. The portfolio keeps the selected token, horizon units, and label threshold next to the metrics. TLOB measurements remain separate because a horizon measured in book updates and a smoothed relative-return target define a different task.

## 2. Treat reconstruction quality as part of the model

Recorded event streams are imperfect observations rather than ready-made training rows. Missing liquidity, stale observations, interrupted feeds, and boundaries between recording segments can create apparently valid sequences with misleading context.

The engineering work therefore included event-driven reconstruction, explicit treatment of absent liquidity, and continuity checks before sequence construction. The principle is to preserve uncertainty about unavailable observations instead of silently fabricating market depth or bridging an invalid interval. This helps keep the model's input meaning consistent across research and inference.

## 3. Respect what was knowable at prediction time

Short-horizon datasets are particularly sensitive to timestamp interpretation. An event received late cannot be treated as information already available earlier. Likewise, a future label should not cross an invalid interval or the end of an observed market segment.

The research pipeline used availability-time semantics and bounded sequence/label intervals. Chronological market-level partitioning and overlap checks at split boundaries address leakage that a random row split could miss. This is a property of the entire data pipeline, not merely a setting in a training function.

## 4. Separate fitting from model selection

Training loss answers whether a model is fitting its training examples. Validation behavior helps decide when that fitting stops improving on a separate period. The saved loss history illustrates how training loss can keep decreasing after validation has stopped improving.

Validation-based checkpoint selection and resumable training state were part of the original workflow. The portfolio publishes the loss evidence without presenting a falling training curve as sufficient proof of generalization.

## 5. Make simple baselines difficult to ignore

At short horizons, an unchanged-price class can dominate the data. High accuracy may therefore reflect class balance rather than useful directional forecasts. The featured 1-second historical result is a concrete example: model accuracy is 92.47%, while always predicting `FLAT` already gives 92.39%.

The evaluation reports accuracy, macro-F1, confusion matrices, and class precision/recall. Macro-F1 treats the three classes equally, while confusion matrices expose errors hidden by the aggregate score. These measures complement each other; none alone demonstrates a trading advantage.

## 6. Compare models on the same opportunities

Two live models can have different valid predictions because of input eligibility, timing, or missing results. Comparing their separate headline scores can confound model quality with which opportunities each happened to score.

The saved DeepLOB live comparison uses identical shared endpoints for compatible tasks. Native per-model coverage remains a separate operational measure. An excluded or unavailable prediction is not automatically a wrong classification, and a missing model result is not a win for another model.

## 7. Measure timeliness with the correct clock

A correct prediction arriving after its target does not answer the live forecasting question. The saved live evaluation therefore requires confirmed publication before the native target. It also distinguishes input-to-publication delay from the shorter result-handoff interval recorded after inference.

The locally paced CPU probes answer another question: how recorded predictions and local availability behave under a simulated schedule. Their static and simulated-on-time cohorts overlap. A small high-accuracy timely subset cannot be presented as accuracy on all opportunities, and local replay timing does not include live network transit.

## 8. What the evidence supports—and what comes next

The work demonstrates integration across market-data preparation, temporal modeling, training workflow, and evaluation. Its results are mixed: some class metrics improve on simple baselines, while other comparisons expose weak directional recall, class imbalance, or insufficient timely availability.

The historical test period was reused, live observations are concentrated in four markets, and the recorded CPU probes are short partial prefixes. A stronger follow-up would freeze a recipe before collecting untouched later market/day groups, preserve coverage accounting, and assess variability across those groups. Executable-price analysis would be a separate study.

## 9. What the public source demonstrates

The public source contains the existing local model and masked preprocessing, together with an offline inference adapter from the earlier portable export. The adapter calls the existing preprocessing and checkpoint loader; it is not presented as the complete original application's inference wrapper. Reviewers can inspect the DeepLOB-inspired neural architecture and exercise training, checkpoint serialization, reload, and prediction through a synthetic-window demonstration.

The synthetic-data generator, small demonstration training loop, CLI packaging, and test scaffolding were assembled for this portfolio. They are distinct from the historical raw-event builder and full training workflow. The demo uses synthetic windows and demonstration training settings to generate its own local checkpoint; its loss and predictions do not reproduce the historical evaluation results.

This separation exposes a substantive, runnable model stage while preserving the limits of what can be independently checked. The documented wider study included reconstruction and dataset construction, but this selected source snapshot does not distribute those original components, private recordings, historical weights, or live trading applications. [SOURCE_SCOPE.md](SOURCE_SCOPE.md) records the existing-versus-new component boundary.
