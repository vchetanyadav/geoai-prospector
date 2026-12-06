# GeoAI-Prospector - run report

*Generated 2026-12-06 22:47 UTC | region: East Tennant, Northern Territory | data source: synthetic | grid EPSG:7853 @ 500 m*

## Model performance

| Validation | ROC-AUC | PR-AUC | base rate |
|---|---|---|---|
| **Spatial block CV (10 km blocks, 2.5 km buffer)** | **0.934** | **0.408** | 0.0040 |
| Spatial block CV, no buffer | 0.936 | 0.497 | 0.0040 |
| Random CV (leaky, for comparison) | 1.000 | 0.962 | 0.0040 |

Held-out capture efficiency (share of known deposits inside the top x % of the area, scored by models that never saw their block): top 5%: 83%, top 10%: 90%, top 20%: 93%

Uncertainty: per-pixel spread of area-percentile rank across the 5 spatial-CV fold models - mean 10.3 pct points, 95th percentile 20.9. High-score, high-spread targets need data before trust.

Synthetic ground-truth check (Model A): 98% of detected deep lineaments lie within 1.5 km of a planted fault; 82% of planted deep-fault length was recovered.

## Does fusion help? (spatial CV ROC-AUC)

| Feature set | ROC-AUC | PR-AUC | features |
|---|---|---|---|
| geophysics_only | 0.788 | 0.020 | 6 |
| structure_only | 0.787 | 0.022 | 8 |
| geochem_only | 0.867 | 0.332 | 5 |
| fused_all | 0.934 | 0.408 | 19 |

## Top targets

| Rank | Status | Score | Rank spread (pct pts) | Area km2 | Why |
|---|---|---|---|---|---|
| 1 | known deposit | 1.00 | ±0.0 | 13.2 | Score 1.00; ranked in the top 0.1% of the area. Main reasons: Au enrichment (ILR pivot z-score) = 2.51 (+2.49); Geochem Cu-Au-Bi signature anomaly = 0.84 (+2.25); Bi enrichment (ILR pivot z-score) = 1.26 (+2.09). Held back by: CNN texture feature 1 = 1.10 (-0.59); CNN reconstruction error (unusual texture) = 0.00 (-0.34). |
| 2 | known deposit | 1.00 | ±0.1 | 23.2 | Score 1.00; ranked in the top 0.1% of the area. Main reasons: Au enrichment (ILR pivot z-score) = 1.39 (+1.76); Geochem Cu-Au-Bi signature anomaly = 0.60 (+1.67); Bi enrichment (ILR pivot z-score) = 1.02 (+1.52). Held back by: Gravity 1st vertical derivative = 0.15 mGal/km (-0.65); Magnetic tilt derivative = -0.20 rad (-0.54). |
| 3 | known deposit | 1.00 | ±0.1 | 15.2 | Score 1.00; ranked in the top 0.1% of the area. Main reasons: Bi enrichment (ILR pivot z-score) = 1.13 (+2.56); Geochem Cu-Au-Bi signature anomaly = 0.55 (+2.09); Lineament intersection / complexity index = 0.16 (+1.59). Held back by: CNN texture feature 1 = 0.97 (-0.54); CNN reconstruction error (unusual texture) = 0.00 (-0.32). |
| 4 | known deposit | 1.00 | ±0.2 | 8.0 | Score 1.00; ranked in the top 0.1% of the area. Main reasons: Bi enrichment (ILR pivot z-score) = 1.26 (+2.88); Au enrichment (ILR pivot z-score) = 1.38 (+2.32); Geochem Cu-Au-Bi signature anomaly = 0.61 (+2.31). Held back by: Magnetic horizontal gradient = 48.23 nT/km (-0.92); CNN texture feature 1 = 2.08 (-0.78). |
| 5 | known deposit | 1.00 | ±0.3 | 5.5 | Score 1.00; ranked in the top 0.1% of the area. Main reasons: Au enrichment (ILR pivot z-score) = 1.70 (+2.32); Bi enrichment (ILR pivot z-score) = 1.10 (+2.15); Geochem Cu-Au-Bi signature anomaly = 0.77 (+1.85). Held back by: Lineament intersection / complexity index = 0.01 (-1.06); Gravity 1st vertical derivative = -3.51 mGal/km (-0.56). |
| 6 | known deposit | 1.00 | ±0.2 | 11.0 | Score 1.00; ranked in the top 0.1% of the area. Main reasons: Au enrichment (ILR pivot z-score) = 1.16 (+2.59); Bi enrichment (ILR pivot z-score) = 1.35 (+2.58); Geochem Cu-Au-Bi signature anomaly = 0.74 (+2.05). Held back by: Lineament intersection / complexity index = 0.00 (-0.81); Magnetic horizontal gradient = 95.81 nT/km (-0.43). |
| 7 | known deposit | 1.00 | ±0.3 | 7.8 | Score 1.00; ranked in the top 0.1% of the area. Main reasons: Bi enrichment (ILR pivot z-score) = 1.26 (+3.31); Geochem Cu-Au-Bi signature anomaly = 0.77 (+2.44); Au enrichment (ILR pivot z-score) = 1.48 (+2.40). Held back by: Magnetic horizontal gradient = 100.94 nT/km (-0.60); Lineament intersection / complexity index = 0.03 (-0.48). |
| 8 | known deposit | 1.00 | ±0.7 | 7.8 | Score 1.00; ranked in the top 0.1% of the area. Main reasons: Geochem Cu-Au-Bi signature anomaly = 0.94 (+3.00); Au enrichment (ILR pivot z-score) = 3.33 (+2.72); Bi enrichment (ILR pivot z-score) = 1.27 (+1.85). Held back by: Distance to mapped fault (geology map) = 4.9 km (-0.82); Cu enrichment (ILR pivot z-score) = -0.29 (-0.65). |
| 9 | known deposit | 1.00 | ±0.7 | 4.5 | Score 1.00; ranked in the top 0.1% of the area. Main reasons: Au enrichment (ILR pivot z-score) = 1.62 (+2.91); Geochem Cu-Au-Bi signature anomaly = 0.61 (+2.10); Magnetic horizontal gradient = 313.01 nT/km (+1.32). Held back by: CNN texture feature 1 = 1.84 (-1.04); CNN texture feature 3 = -0.22 (-0.62). |
| 10 | known deposit | 1.00 | ±0.4 | 5.8 | Score 1.00; ranked in the top 0.1% of the area. Main reasons: Bi enrichment (ILR pivot z-score) = 1.90 (+3.38); Geochem Cu-Au-Bi signature anomaly = 0.71 (+2.18); Au enrichment (ILR pivot z-score) = 0.77 (+1.41). Held back by: Lineament intersection / complexity index = 0.00 (-0.97); Gravity 1st vertical derivative = -2.16 mGal/km (-0.51). |

## Top greenfield targets (no known deposit within 1 km)

| Rank | Score | Rank spread (pct pts) | Area km2 | Peak (MGA E, N) | Why |
|---|---|---|---|---|---|
| 26 | 1.00 | ±0.3 | 0.2 | 602250, 7817250 | Score 1.00; ranked in the top 0.6% of the area. Main reasons: Au enrichment (ILR pivot z-score) = 1.48 (+2.33); Geochem Cu-Au-Bi signature anomaly = 0.68 (+1.74); Magnetic horizontal gradient = 310.97 nT/km (+1.48). Held back by: CNN texture feature 1 = 0.92 (-1.15); CNN texture feature 3 = -0.24 (-0.98). |
| 27 | 0.99 | ±0.1 | 0.2 | 559250, 7824750 | Score 0.99; ranked in the top 0.7% of the area. Main reasons: Bi enrichment (ILR pivot z-score) = 1.23 (+2.77); Geochem Cu-Au-Bi signature anomaly = 0.57 (+2.32); Magnetic horizontal gradient = 270.80 nT/km (+1.01). Held back by: CNN texture feature 1 = 2.17 (-1.18); Magnetic intensity (RTP) = 1605.78 nT (-0.47). |
| 28 | 0.97 | ±0.4 | 0.2 | 584750, 7824250 | Score 0.97; ranked in the top 1.0% of the area. Main reasons: Au enrichment (ILR pivot z-score) = 1.24 (+2.70); Lineament intersection / complexity index = 0.16 (+1.33); Magnetic horizontal gradient = 208.72 nT/km (+1.13). Held back by: CNN texture feature 1 = 1.81 (-1.40); CNN texture feature 3 = -0.25 (-1.21). |
| 29 | 0.89 | ±0.5 | 0.2 | 581250, 7827250 | Score 0.89; ranked in the top 1.3% of the area. Main reasons: Geochem Cu-Au-Bi signature anomaly = 0.56 (+2.47); Au enrichment (ILR pivot z-score) = 1.01 (+1.73); Bi enrichment (ILR pivot z-score) = 0.95 (+1.47). Held back by: Cu enrichment (ILR pivot z-score) = -1.42 (-3.33); CNN texture feature 1 = 0.93 (-0.74). |
| 30 | 0.89 | ±0.4 | 0.2 | 582250, 7825750 | Score 0.89; ranked in the top 1.3% of the area. Main reasons: Bi enrichment (ILR pivot z-score) = 1.15 (+2.26); Magnetic horizontal gradient = 279.10 nT/km (+1.12); Au enrichment (ILR pivot z-score) = 0.80 (+1.03). Held back by: CNN texture feature 1 = 1.65 (-1.46); Distance to deep gravity lineament (CV-detected) = 4.0 km (-0.94). |
| 31 | 0.89 | ±0.4 | 0.2 | 581750, 7826250 | Score 0.89; ranked in the top 1.3% of the area. Main reasons: Bi enrichment (ILR pivot z-score) = 1.60 (+2.47); Geochem Cu-Au-Bi signature anomaly = 0.67 (+2.44); Distance to mapped fault (geology map) = 0.0 km (+0.90). Held back by: CNN texture feature 1 = 1.43 (-1.43); Au enrichment (ILR pivot z-score) = 0.10 (-1.37). |
| 32 | 0.89 | ±0.2 | 1.8 | 565750, 7872750 | Score 0.89; ranked in the top 1.3% of the area. Main reasons: Cu enrichment (ILR pivot z-score) = 0.94 (+1.03); Magnetic horizontal gradient = 434.82 nT/km (+1.02); Geochem Cu-Au-Bi signature anomaly = 0.42 (+0.88). Held back by: Lineament intersection / complexity index = 0.02 (-1.47); Magnetic tilt derivative = -0.44 rad (-0.88). |
| 33 | 0.87 | ±2.8 | 0.5 | 594750, 7841750 | Score 0.87; ranked in the top 1.4% of the area. Main reasons: Au enrichment (ILR pivot z-score) = 1.12 (+2.37); Geochem Cu-Au-Bi signature anomaly = 0.72 (+1.70); Cu enrichment (ILR pivot z-score) = 1.00 (+0.64). Held back by: CNN reconstruction error (unusual texture) = 0.00 (-1.12); Magnetic horizontal gradient = 28.78 nT/km (-1.04). |
| 34 | 0.86 | ±0.3 | 0.2 | 603750, 7820750 | Score 0.86; ranked in the top 1.4% of the area. Main reasons: Geochem Cu-Au-Bi signature anomaly = 0.61 (+2.04); Lineament intersection / complexity index = 0.08 (+1.26); Bi enrichment (ILR pivot z-score) = 0.83 (+1.22). Held back by: Cu enrichment (ILR pivot z-score) = -0.99 (-3.27); Magnetic tilt derivative = -0.87 rad (-1.13). |
| 35 | 0.85 | ±0.2 | 0.5 | 600750, 7822250 | Score 0.85; ranked in the top 1.4% of the area. Main reasons: Lineament intersection / complexity index = 0.09 (+1.72); Magnetic horizontal gradient = 493.33 nT/km (+1.24); Distance to mapped fault (geology map) = 0.5 km (+0.88). Held back by: Cu enrichment (ILR pivot z-score) = 0.02 (-1.12); CNN texture feature 2 = -1.00 (-0.76). |

## Figures

![shap_beeswarm.png](shap_beeswarm.png)
![shap_importance.png](shap_importance.png)
![shap_target1.png](shap_target1.png)