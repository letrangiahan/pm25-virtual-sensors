# Follow-up analyses for Bogota, London, Oslo and Hong Kong
Written 29 December 2026, before any of these runs, after the leave-one-station-out results of the four networks were known.

Scripts, models, seeds and settings are those of the seven earlier networks; only the data loader is extended.
1. **Several stations hidden** (group_out.py): ten random groups of 20 % and ten of 50 % of the stations (generator seed 7), and every cluster of a
   k-means partition of the coordinates. Cluster count: the rule already in the script is kept (3 up to 6 stations, 4 up to 12, 5 above 12),
   so all four networks (13 to 20 stations) get 5 clusters. A cluster may hold a single station. Slovenia (21) and Seoul (25) also had 5.
   Models: Ridge, and LightGBM with seeds 42, 43, 44, as before.
2. **Learned models with spatial information** (spatial_learned.py): variants base, +spatial, +spatial+coordinates, regression kriging; Ridge, LightGBM, MLP;
   three seeds; MLP cap 80,000 rows, 40,000 for London. Holm must be recomputed over 11 networks x 3 models x 3 variants = 99 comparisons.
3. **Station-level analysis** (station_level.py): same predictors and mixed model over all 148 stations of the 11 networks.
4. **Days above 35 ug/m3** (exceedance.py): LightGBM seed 42, days with at least 18 hourly values.
Not repeated: subsampling (paper: only Seoul, Slovenia, Beijing), SHAP case studies, frozen-run threshold and raw-data sensitivity.
