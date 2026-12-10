# Staged-update crop state estimation

A daily crop-state estimator with a latent state. The state first propagates with the agronomic clock, then incorporates available satellite and fixed-station observations, and finally receives a gated phone update. The three stages share one decoder for leaf area index (LAI), aboveground dry biomass (AGB), leaf nitrogen concentration (LNC) and development stage (DVS).

## Run the example

Use Python 3.11 or newer.

```sh
python -m pip install .
python demo.py
```
