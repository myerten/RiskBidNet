# RiskBidNet

**RiskBidNet: Probabilistic Forecast-to-Decision Bidding for Battery Storage With Uncertainty-Aware Imbalance Activation**

Code for the RiskBidNet manuscript (under review at IEEE Access).
Author: Mustafa Yasin Erten, Kırıkkale University (mustafaerten@kku.edu.tr).

## Overview

RiskBidNet links a probabilistic day-ahead price forecaster to a risk-aware bidding
decision for a battery energy storage system (BESS):

1. **Probabilistic forecasting.** A Transformer encoder with monotone quantile heads for
   the day-ahead price and the imbalance spread, followed by PIT-based quantile
   recalibration.
2. **Scenario generation.** Gaussian-copula sampling of hourly price scenarios from the
   recalibrated quantiles (K = 100).
3. **Decision layer.** A CVaR-regularised linear programme for day-ahead
   charge/discharge bids (α = 0.95, λ = 1).
4. **Imbalance activation.** Committed imbalance participation is switched on only when a
   moving-block bootstrap lower confidence bound (γ = 0.95) on the risk-adjusted gain
   over the day-ahead fallback is positive.

Markets: Belgium (BE), France (FR) and Austria (AT), hourly ENTSO-E data; 2023 is used
for validation and 2024–2025 (726 days) for testing. The notebook evaluates benchmarks
B1–B10, a LEAR-QRA external baseline, encoder ablations (Transformer, GRU, TCN),
gate ablations and multi-seed moving-block bootstrap significance tests.

## Repository contents

| Path | Content |
|---|---|
| `notebooks/RiskBidNet_FINAL_RUN.ipynb` | Full pipeline: data loading, model training/loading, scenario generation, CVaR optimisation, all tables and figures of the paper, ablations and significance tests |
| `requirements.txt` | Python packages used |

## Running

The notebook is written for Google Colab with Google Drive mounted. It expects this
layout on Drive:

```
MyDrive/RiskBidNet/
├── data/
│   ├── BE_features_hourly_with_cross_border_flows.csv
│   ├── FR_features_hourly_with_cross_border_flows.csv
│   └── AT_features_hourly_with_cross_border_flows.csv
├── ckpt_gated_v2/      # model checkpoints (created on first run)
└── outputs_gated/      # tables, figures and cached results (created on first run)
```

Each feature file contains hourly day-ahead and imbalance prices, load and wind/solar
forecasts and cross-border flows from the
[ENTSO-E Transparency Platform](https://transparency.entsoe.eu). The data can be
downloaded there with a personal API token; it is not redistributed here.

The final evaluation uses a frozen set of trained models stored in
`outputs_gated/FROZEN_MODELS_v15/` and checks each file against a SHA-256 manifest.
Training all models and running every experiment takes many GPU hours; intermediate
results are cached in `outputs_gated/`, so later runs reuse them.

## License

MIT License (see `LICENSE`).

## Citation

Citation details will be added after publication.
