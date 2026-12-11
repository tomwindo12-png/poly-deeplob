# Selected source and demonstration scope

This snapshot exposes an existing model stage from a larger research project.
It is not the complete operating application or the complete historical
training pipeline.

| Component | Origin and purpose |
|---|---|
| `src/polymarket_deeplob/model.py` | Existing project implementation: the DeepLOB-inspired neural model, masked feature transform, and compatible checkpoint loader. The portable export preserves that source body and adds two attribution comments. |
| `src/polymarket_deeplob/inference.py` | Offline adapter retained from the earlier portable package. It calls the existing model loader and feature transform to predict from one supplied window. It does not collect data or send orders. |
| Synthetic demo and CLI | Portfolio demonstration helpers. They exercise the real model on fictional windows and save a new local demo checkpoint. They are not the historical recorder, dataset builder, or full trainer. |
| Tests | Portfolio software checks for the selected implementation and demo. Passing tests does not establish market forecasting performance. |
| `data/` and `assets/` | Reviewed aggregate evidence and figures from saved experiments, kept separate from synthetic demo outputs. |

## Deliberate public implementation details

The selected model code makes its tensor layout, presence mask, fixed feature
transform, neural layers, default dimensions, and checkpoint compatibility
checks inspectable. These implementation details are part of this source
snapshot, rather than being hidden behind aggregate metrics alone.

The demo uses newly generated synthetic windows and a brief training job. Its
default model dimensions match the selected implementation; smaller dimensions
can be requested for a quick software check. Its data, training settings and
results are demonstration settings, not a disclosure of the current live
trading configuration or a reproduction of the saved experiments.

## What is excluded

- Raw private market recordings and the full processed historical datasets.
- Historical model weights, optimizer states, and individual prediction journals.
- Original event-stream reconstruction and dataset-building implementation.
- Full historical trainer, data cache, global data registry, and live collectors.
- Operating interfaces, live execution integration, and trading strategies.

The exported implementation can be newer than a saved experiment. Source
availability does not prove which source version generated every historical
score. Reproducing those scores would require the corresponding data, model
weights or retraining procedure, split manifests, and environment records.

See [results](RESULTS.md), [engineering decisions](ENGINEERING.md), and
[attribution and license status](THIRD_PARTY_NOTICES.md).
