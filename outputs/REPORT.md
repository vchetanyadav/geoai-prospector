# GeoAI-Prospector - run report

*Generated 2026-11-29 22:42 UTC | region: East Tennant, Northern Territory | data source: synthetic | grid EPSG:7853 @ 500 m*

## Model performance

| Validation | ROC-AUC | PR-AUC | base rate |
|---|---|---|---|
| **Spatial block CV (10 km blocks, 2.5 km buffer)** | **0.934** | **0.423** | 0.0040 |
| Spatial block CV, no buffer | 0.930 | 0.497 | 0.0040 |
| Random CV (leaky, for comparison) | 1.000 | 0.956 | 0.0040 |

Held-out capture efficiency (share of known deposits inside the top x % of the area, scored by models that never saw their block): top 5%: 73%, top 10%: 87%, top 20%: 93%

Uncertainty: per-pixel spread of area-percentile rank across the 5 spatial-CV fold models - mean 10.3 pct points, 95th percentile 20.1. High-score, high-spread targets need data before trust.

Synthetic ground-truth check (Model A): 98% of detected deep lineaments lie within 1.5 km of a planted fault; 82% of planted deep-fault length was recovered.

## Does fusion help? (spatial CV ROC-AUC)

| Feature set | ROC-AUC | PR-AUC | features |
|---|---|---|---|
| geophysics_only | 0.788 | 0.020 | 6 |
| structure_only | 0.760 | 0.051 | 8 |
| geochem_only | 0.867 | 0.332 | 5 |
| fused_all | 0.934 | 0.423 | 19 |

## Top targets

| Rank | Status | Score | Rank spread (pct pts) | Area km2 | Why |
|---|---|---|---|---|---|
| 1 | known deposit | 1.00 | ±0.0 | 13.5 | Score 1.00; ranked in the top 0.1% of the area. Main reasons: Au enrichment (ILR pivot z-score) = 2.51 (+2.42); Bi enrichment (ILR pivot z-score) = 1.26 (+2.07); Geochem Cu-Au-Bi signature anomaly = 0.84 (+1.98). Held back by: CNN texture feature 1 = 0.96 (-0.45); Magnetic intensity (RTP) = 1265.41 nT (-0.25). |
| 2 | known deposit | 1.00 | ±0.2 | 9.0 | Score 1.00; ranked in the top 0.1% of the area. Main reasons: Bi enrichment (ILR pivot z-score) = 1.58 (+3.00); Au enrichment (ILR pivot z-score) = 2.17 (+2.46); Geochem Cu-Au-Bi signature anomaly = 0.77 (+2.07). Held back by: CNN texture feature 1 = 1.82 (-0.70); Lineament intersection / complexity index = 0.02 (-0.50). |
| 3 | known deposit | 1.00 | ±0.0 | 15.2 | Score 1.00; ranked in the top 0.1% of the area. Main reasons: Bi enrichment (ILR pivot z-score) = 1.13 (+2.55); Geochem Cu-Au-Bi signature anomaly = 0.55 (+1.75); Lineament intersection / complexity index = 0.16 (+1.42). Held back by: Magnetic tilt derivative = -0.09 rad (-0.54); CNN texture feature 1 = 0.87 (-0.36). |
| 4 | known deposit | 1.00 | ±0.1 | 22.2 | Score 1.00; ranked in the top 0.1% of the area. Main reasons: Au enrichment (ILR pivot z-score) = 1.39 (+1.74); Bi enrichment (ILR pivot z-score) = 1.02 (+1.61); Geochem Cu-Au-Bi signature anomaly = 0.60 (+1.48). Held back by: Magnetic tilt derivative = -0.20 rad (-0.67); Gravity 1st vertical derivative = 0.15 mGal/km (-0.56). |
| 5 | known deposit | 1.00 | ±0.3 | 5.8 | Score 1.00; ranked in the top 0.1% of the area. Main reasons: Au enrichment (ILR pivot z-score) = 1.70 (+2.49); Bi enrichment (ILR pivot z-score) = 1.10 (+2.33); Geochem Cu-Au-Bi signature anomaly = 0.77 (+1.67). Held back by: Lineament intersection / complexity index = 0.01 (-1.10); Gravity 1st vertical derivative = -3.51 mGal/km (-0.57). |
| 6 | known deposit | 1.00 | ±0.2 | 11.0 | Score 1.00; ranked in the top 0.1% of the area. Main reasons: Au enrichment (ILR pivot z-score) = 1.98 (+2.77); Bi enrichment (ILR pivot z-score) = 1.06 (+1.96); Geochem Cu-Au-Bi signature anomaly = 0.98 (+1.84). Held back by: Lineament intersection / complexity index = 0.00 (-0.81); Magnetic horizontal gradient = 127.89 nT/km (-0.50). |
| 7 | known deposit | 1.00 | ±0.7 | 6.5 | Score 1.00; ranked in the top 0.1% of the area. Main reasons: Au enrichment (ILR pivot z-score) = 3.33 (+2.86); Geochem Cu-Au-Bi signature anomaly = 0.94 (+2.82); Bi enrichment (ILR pivot z-score) = 1.27 (+1.77). Held back by: Cu enrichment (ILR pivot z-score) = -0.29 (-0.81); Distance to mapped fault (geology map) = 4.9 km (-0.74). |
| 8 | known deposit | 1.00 | ±0.3 | 8.0 | Score 1.00; ranked in the top 0.1% of the area. Main reasons: Au enrichment (ILR pivot z-score) = 1.11 (+2.93); Bi enrichment (ILR pivot z-score) = 1.13 (+2.32); Geochem Cu-Au-Bi signature anomaly = 0.58 (+2.17). Held back by: CNN texture feature 3 = -0.19 (-0.87); CNN texture feature 2 = 0.04 (-0.28). |
| 9 | known deposit | 1.00 | ±0.5 | 9.2 | Score 1.00; ranked in the top 0.1% of the area. Main reasons: Au enrichment (ILR pivot z-score) = 1.65 (+2.97); Bi enrichment (ILR pivot z-score) = 1.16 (+2.41); Geochem Cu-Au-Bi signature anomaly = 0.55 (+2.19). Held back by: Cu enrichment (ILR pivot z-score) = -0.19 (-1.16); CNN texture feature 1 = 1.47 (-0.83). |
| 10 | known deposit | 1.00 | ±0.4 | 5.5 | Score 1.00; ranked in the top 0.1% of the area. Main reasons: Bi enrichment (ILR pivot z-score) = 1.90 (+3.29); Geochem Cu-Au-Bi signature anomaly = 0.71 (+1.84); Magnetic tilt derivative = 1.35 rad (+1.60). Held back by: Lineament intersection / complexity index = 0.00 (-1.00); CNN texture feature 1 = 3.57 (-0.44). |

## Top greenfield targets (no known deposit within 1 km)

| Rank | Score | Rank spread (pct pts) | Area km2 | Peak (MGA E, N) | Why |
|---|---|---|---|---|---|
| 26 | 1.00 | ±0.3 | 0.2 | 602250, 7817250 | Score 1.00; ranked in the top 0.6% of the area. Main reasons: Au enrichment (ILR pivot z-score) = 1.48 (+2.32); Magnetic horizontal gradient = 310.97 nT/km (+1.80); Geochem Cu-Au-Bi signature anomaly = 0.68 (+1.64). Held back by: CNN texture feature 3 = -0.22 (-0.96); CNN texture feature 1 = 0.89 (-0.94). |
| 27 | 1.00 | ±0.1 | 0.5 | 559250, 7824750 | Score 1.00; ranked in the top 0.6% of the area. Main reasons: Bi enrichment (ILR pivot z-score) = 1.23 (+2.51); Geochem Cu-Au-Bi signature anomaly = 0.57 (+1.99); Magnetic horizontal gradient = 270.80 nT/km (+1.44). Held back by: CNN texture feature 1 = 1.95 (-1.33); Magnetic intensity (RTP) = 1605.78 nT (-0.51). |
| 28 | 0.98 | ±0.4 | 1.8 | 603250, 7818750 | Score 0.98; ranked in the top 0.9% of the area. Main reasons: Lineament intersection / complexity index = 0.12 (+1.85); Magnetic horizontal gradient = 314.40 nT/km (+1.64); Distance to mapped fault (geology map) = 0.5 km (+0.99). Held back by: Geochem Cu-Au-Bi signature anomaly = 0.20 (-1.20); Au enrichment (ILR pivot z-score) = -0.08 (-0.97). |
| 29 | 0.93 | ±0.6 | 0.2 | 584750, 7824250 | Score 0.93; ranked in the top 1.1% of the area. Main reasons: Au enrichment (ILR pivot z-score) = 1.24 (+2.70); Magnetic horizontal gradient = 208.72 nT/km (+1.36); Lineament intersection / complexity index = 0.16 (+1.34). Held back by: CNN texture feature 3 = -0.20 (-1.29); CNN texture feature 1 = 1.64 (-1.22). |
| 30 | 0.92 | ±0.6 | 0.2 | 581250, 7827250 | Score 0.92; ranked in the top 1.2% of the area. Main reasons: Geochem Cu-Au-Bi signature anomaly = 0.56 (+2.28); Au enrichment (ILR pivot z-score) = 1.01 (+1.71); Bi enrichment (ILR pivot z-score) = 0.95 (+1.49). Held back by: Cu enrichment (ILR pivot z-score) = -1.42 (-3.02); CNN reconstruction error (unusual texture) = 0.00 (-0.59). |
| 31 | 0.91 | ±0.3 | 1.5 | 566250, 7872750 | Score 0.91; ranked in the top 1.2% of the area. Main reasons: Bi enrichment (ILR pivot z-score) = 1.06 (+1.71); Cu enrichment (ILR pivot z-score) = 0.96 (+1.08); Magnetic horizontal gradient = 281.34 nT/km (+0.77). Held back by: Magnetic tilt derivative = -0.88 rad (-1.39); Lineament intersection / complexity index = 0.02 (-0.97). |
| 32 | 0.89 | ±2.6 | 0.5 | 594750, 7841750 | Score 0.89; ranked in the top 1.3% of the area. Main reasons: Au enrichment (ILR pivot z-score) = 1.12 (+2.32); Geochem Cu-Au-Bi signature anomaly = 0.72 (+1.53); Cu enrichment (ILR pivot z-score) = 1.00 (+0.55). Held back by: Magnetic horizontal gradient = 28.78 nT/km (-0.82); Magnetic tilt derivative = -1.19 rad (-0.79). |
| 33 | 0.88 | ±0.5 | 0.2 | 582250, 7825750 | Score 0.88; ranked in the top 1.3% of the area. Main reasons: Bi enrichment (ILR pivot z-score) = 1.15 (+2.21); Magnetic horizontal gradient = 279.10 nT/km (+1.36); Au enrichment (ILR pivot z-score) = 0.80 (+0.92). Held back by: CNN texture feature 1 = 1.49 (-1.22); Distance to deep gravity lineament (CV-detected) = 4.0 km (-1.03). |
| 34 | 0.87 | ±0.5 | 0.2 | 581750, 7826250 | Score 0.87; ranked in the top 1.3% of the area. Main reasons: Bi enrichment (ILR pivot z-score) = 1.60 (+2.58); Geochem Cu-Au-Bi signature anomaly = 0.67 (+2.09); Magnetic horizontal gradient = 207.48 nT/km (+0.95). Held back by: Au enrichment (ILR pivot z-score) = 0.10 (-1.44); CNN texture feature 1 = 1.30 (-1.28). |
| 35 | 0.84 | ±0.5 | 0.2 | 603750, 7820750 | Score 0.84; ranked in the top 1.4% of the area. Main reasons: Geochem Cu-Au-Bi signature anomaly = 0.61 (+1.64); Magnetic horizontal gradient = 361.32 nT/km (+1.29); Bi enrichment (ILR pivot z-score) = 0.83 (+1.23). Held back by: Cu enrichment (ILR pivot z-score) = -0.99 (-3.29); Magnetic tilt derivative = -0.87 rad (-1.14). |

## Figures

![shap_beeswarm.png](shap_beeswarm.png)
![shap_importance.png](shap_importance.png)
![shap_target1.png](shap_target1.png)