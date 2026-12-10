# Staged-update crop state estimation

A daily crop-state estimator with a 96-dimensional latent state. The state first propagates with the agronomic clock, then incorporates available satellite and fixed-station observations, and finally receives a gated phone update. The three stages share one decoder for leaf area index (LAI), aboveground dry biomass (AGB), leaf nitrogen concentration (LNC) and development stage (DVS).

## Run the example

Use Python 3.11 or newer. From the unzipped directory:

```sh
python -m pip install .
python demo.py
```

The default command checks the distributed JPEG files against their SHA-256 digests and prints the trait values (including missing LAI) and relative observation days. To run the image-to-state demonstration:
```sh
python -m pip install ".[vision]"
python demo.py --backbone /path/to/backbone.safetensors
```

For GPU image extraction, add `--device cuda`. The demonstration builds a daily sequence from season start through the visit and places each included observation at its acquisition day. Unprovided observations are masked. The crop model is randomly initialized with unit output scales. To supply the auxiliary phone vector from an independent grouped training fit, use `--phone-features LAI AGB LNC DVS` with the four standardized kernel estimates. The image-only phone demonstration defaults to a zero auxiliary vector. The field measurements are labels.

## Source map

| File | Main entry and role |
| --- | --- |
| `staged_crop/model.py` | `StagedUpdateCropStateEstimator`, `CropFilter.forward`, `transitions`, `open_loop`, `decode`. Source-specific encoders map observations to 64 dimensions. Regular observations share a rate-based update. The phone observation has a separate sigmoid gate. `FilteringOutput` exposes the three states and per-source update strengths. |
| `staged_crop/schema.py`, `data.py` | Daily tensors, masks, trait targets, compact observations and eight-dimensional clock. `SeasonData` exposes the unaugmented features. `ModelData` attaches the grouped phone estimates and adds training-time masks and labeled forecast anchors. |
| `staged_crop/satellite.py`, `satellite.json` | Band order, training normalization and observation-condition schema for the three satellite sources. The bundled statistics come from the joint-year training split used for the example. Refit band statistics on the training portion of any new split. |
| `staged_crop/vision.py` | `FrozenDINOv3` wraps the external timm backbone; `frame_summary` pools valid spatial patches. For image inputs install the vision extra with `python -m pip install ".[vision]"`. Set `VisionConfig(weights_path=...)` to a separately obtained backbone checkpoint. For a batch of equally sized RGB frames, use `extract_descriptors(backbone, images, source)`. The station branch uses CLS and global patch mean; the phone branch uses CLS and four quadrant means with four view indicators. |
| `staged_crop/phone_kernel.py` | `events` extracts clock, CLS and pooled patch descriptors from unaugmented CPU data. `fit_grouped` produces out-of-fold estimates and a training-only reference. Five outer group folds and four inner folds protect the held-out groups. `apply_reference` transfers the full training reference to validation or test events. Scatter the four standardized estimates into the daily tensor for `ModelData` using the coordinates returned by `events`. Use linked monitoring-season groups for the folds. |
| `staged_crop/losses.py` | `final_objective` combines normal and pre-phone trait supervision, open-loop prediction, JEPA targets from an EMA teacher, alignment, variance and dynamic supervision. The latter links adjacent measured dates for AGB and DVS and includes soft penalties on DVS propagation and revisions. |
| `staged_crop/training.py`, `sampling.py`, `metrics.py`, `options.json` | `fit(train, validation, seed)` fits on CPU with the final settings and returns the validation-selected model and epoch. The criterion averages four RMSEs standardized by training standard deviations. The formal protocols used the same five seeds (42, 123, 3407, 2025, 2026). |
| `demo.py` | A complete tensor construction and three-stage inference example. Use `model.eval()` and `torch.inference_mode()` for inference. |

## Input contract for your own seasons

For `SeasonData(units, tensors, banks, scales)` and `ModelData(..., phone_features)`, `units` is an ordered sequence of unique season keys. Supply CPU tensors. Use separate training and validation collections, with the same training-derived scales. Both the data and the fitted statistics are protocol-specific.

- `day` is an integer calendar of shape [B,T], in contiguous days within each season. `active` marks real days before right padding. `known_dat` marks availability of transplant timing, and `segment` identifies the station camera segment for relative JEPA targets.
- `available` has shape [B,T,5], ordered S2, LS, S1, STA, PHONE. `labels` and `valid` have shape [B,T,4] in LAI, AGB, LNC, DVS order. Missing labels use NaN and a false validity flag. Label units follow the paper (LAI in m²/m², AGB in kg/ha, DVS on a 0–2 scale; LNC is leaf nitrogen mass fraction in percent).
- Each source bank has `indices` with rows [season index, day index] and corresponding `values`. Satellite vectors contain standardized bands, band validity, acquisition conditions and condition validity. STA and PHONE accept [N,7,768] descriptors in CLS, patch mean, four quadrants and patch deviation order. PHONE additionally takes an integer `views` tensor with 0=A, 1=B, 2=C and 3=D. The extra `phone_features` tensor has shape [B,T,4].
- `scales` maps trait names to population standard deviations of valid training labels. `fit` derives output centers from the same training set. Use `torch.save(model.state_dict(), ...)` if retaining a fitted model. Supply its training centers, scales and sensor widths at construction before restoring a state dictionary.

## Public field example

The sample uses the public plot identifier `plot_001`. Day 0 is the first day in the season calendar. Sentinel-1 was observed on day 43. Field measurements, one station frame and four views from one phone replicate were collected on day 45. LAI is missing (blank in CSV and null in JSON). AGB is 2160.21 kg/ha, LNC is 3.35%, and DVS is 0.48.

The manifest and CSVs use season-relative days and public image paths. The satellite table contains the radar bands and acquisition conditions used by the encoder. The JPEGs retain the image pixels used by the model.
