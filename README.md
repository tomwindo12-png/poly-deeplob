# Order-Book Forecasting with DeepLOB

**From imperfect market events to multi-horizon forecasts, with baseline comparisons and timing-aware evaluation.**

This project applied DeepLOB-inspired modeling to recorded Polymarket contract order books. It combines market-data engineering, sequence learning, chronological evaluation, and analysis of what changes when predictions must become available before their targets.

This research snapshot includes the **existing DeepLOB model and masked preprocessing, with an offline inference adapter**, together with selected aggregate evidence and an engineering narrative. A new synthetic-data demonstration exercises training, checkpoint save/reload, and inference through that model. Live model labels remain anonymized.

The wider study covered an end-to-end market-data pipeline. The selected public source focuses on the **model stage**; the original raw-event reconstruction and dataset-building implementation is not part of this snapshot.

## What I built and investigated

- An event-driven research pipeline connecting recorded order books, data-quality handling, sequence construction, model training, and evaluation.
- A DeepLOB-inspired CNN–Inception–LSTM adaptation for several short-term prediction horizons.
- Chronological evaluation and validation-based checkpoint selection, with class-level metrics alongside simple baselines.
- Live comparisons on matching endpoints, publication-time eligibility, and separate accounting for scoring coverage and latency.
- Follow-up analysis showing how strong static accuracy can coexist with low timely availability.

```text
Recorded market events → Quality-controlled sequences → Multi-horizon forecasts
                                                             ↓
                         Baselines + class metrics + timing + coverage analysis
```

Read [the engineering narrative](ENGINEERING.md) for the design decisions and [the results](RESULTS.md) for all reported cohorts and limitations.

## Selected evidence

The historical featured DeepLOB experiment predicts the **UP token's mid-price movement over 1/2/3/5/10 seconds**, using a **0.025 absolute contract-price threshold**. It does not directly predict BTC direction or market settlement.

At 10 seconds, its macro-F1 is **0.517**, versus **0.242** for always predicting `FLAT`. The 1-second model accuracy of 92.47% is close to the baseline's 92.39%, illustrating why headline accuracy alone is misleading.

![Training and validation loss](assets/training_validation_loss.png)

![Historical model metrics against an always-FLAT baseline](assets/evaluation_vs_flat_baseline.png)

A separate saved DeepLOB live snapshot uses threshold **0.005**. Three models are compared on **435 identical endpoints per model/horizon across four markets**. TLOB evidence is reported separately because its native horizons count order-book updates and its target is a smoothed relative return. [Full results and interpretation](RESULTS.md).

## Run the model demonstration

From this folder, with Python 3.10 or newer, install the package and run its CPU demonstration:

```bash
python -m pip install -e .
python -m polymarket_deeplob demo --output artifacts/demo
python -m polymarket_deeplob predict --checkpoint artifacts/demo/synthetic_model.pt --window artifacts/demo/synthetic_window.npz
python -m unittest discover -s tests -v
```

The demo generates synthetic order-book windows, trains the public model, saves a checkpoint, reloads it, and performs inference. No GPU is required. Its results demonstrate software behavior, not predictive skill on real markets. The output directory must be new or empty; use another path, such as `artifacts/demo2`, for a repeat run.

Generated outputs include `synthetic_model.pt`, `synthetic_window.npz`, and `synthetic_report.json`. The separate `predict` command reloads the generated checkpoint and processes the saved example window.

The neural model and preprocessing come from the existing implementation. The offline inference adapter comes from its earlier portable export and calls the same preprocessing and checkpoint loader. The synthetic-window generator, demonstration training wrapper, command-line packaging, and test scaffolding were prepared for this portfolio. [Source scope](SOURCE_SCOPE.md) distinguishes these components. The small synthetic training job uses demonstration data and settings, rather than the historical experiment dataset and recipe. Its newly generated checkpoint is a local demo artifact, not a recovered historical model.

The `data/` folder contains selected aggregate tables and a saved loss history. The figures are drawn from documented experiment records; the synthetic demo does not regenerate their scores. There is no walkthrough video of the original research application in this snapshot yet.

## Evidence limits

The historical evaluation day was reused across experiments, and sequence windows overlap. The live snapshot covers only four markets. The CPU probes cover short recorded prefixes rather than complete live market sessions. Detailed limitations remain beside the results instead of being hidden behind a single winning score.

Original processed datasets are currently unavailable, and historical weights are not distributed. A full rerun of the historical experiments is therefore not provided. Raw private data, full prediction journals, live operating components, and trading logic remain outside this research snapshot. Classification results do not establish executable trading returns.

## Attribution

Architectural inspiration: Zihao Zhang, Stefan Zohren, and Stephen Roberts, **DeepLOB: Deep Convolutional Neural Networks for Limit Order Books** ([paper](https://arxiv.org/abs/1808.03668)). This project applies and adapts that approach; it does not claim to have invented DeepLOB or reproduced the paper's benchmark results.
