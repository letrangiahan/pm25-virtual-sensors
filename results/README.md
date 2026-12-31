# Result files

All files use the strict protocol and hold the twelve networks (165 stations) unless noted. RMSE, MAE and bias are in µg/m³. "Penalty" is the RMSE of the model that never saw the station divided by the RMSE of the model that did, minus 1. Intervals are 95 % station-bootstrap intervals.

## 1_one_station_hidden

| File | Content |
|---|---|
| `summary_full.csv` | Ridge, LightGBM, MLP per network: seen and unseen RMSE, penalty, comparison with the network mean. Rows ending in `_raw` or `_noLockdown` are sensitivity runs |
| `per_station_full.csv` | The same per station, model, setting and seed |
| `season_full.csv` | RMSE by season |
| `network_info_full.json` | Stations, period, correlation between stations, spread of station levels, values removed by cleaning |
| `strict_rmse_per_station.csv` | RMSE of the baselines and tabular models per unseen station; input of the tests |
| `baselines_all_per_station.csv` | The five baselines per station |
| `tost_holm.csv`, `tost_holm_100k.csv` | Equivalence (±2 %) and difference tests of the tabular models, 63 comparisons, 5,000 and 100,000 resamples |
| `pooled_tests_200k.csv` | Tabular and recurrent models as one family of 126 comparisons |
| `network_correlations.csv` | Penalty against number of stations, correlation and spread of levels |
| `mae_bias_per_station.csv` | RMSE, MAE and bias of all nine models and five baselines per station |
| `mae_tests.csv` | The comparison with the best baseline repeated with MAE |
| `sign_flip_tests.csv` | Post-hoc check: sign-flip test instead of the station bootstrap, for all nine learned models |
| `no_weather_HCMC.csv` | Post-hoc check: Ridge and LightGBM in Ho Chi Minh City with and without the weather inputs, mean of three seeds |

## 2_recurrent_models

| File | Content |
|---|---|
| `dl_summary.csv`, `dl_rmse_per_station.csv`, `dl_runs.csv` | LSTM, BiLSTM, GRU per network; per station; per station, setting and seed |
| `dl_tost_holm.csv` | Tests: columns `_dl` for the 63 comparisons of the recurrent models, `_all6` for one family with the tabular models |

## 3_graph_models

| File | Content |
|---|---|
| `gnn_summary.csv`, `gnn_rmse_per_station.csv`, `gnn_runs.csv` | GCN, GAT, GAT-24h per network; per station, next to the other models; per station, setting and seed |
| `gnn_tests.csv`, `gnn_tests_100k.csv` | Tests with 5,000 and 100,000 resamples: family `primary` (network median and best baseline) and `secondary` (kriging, GRU, LightGBM with spatial inputs) |

## 4_several_stations_hidden

`group_out_<network>.csv` and `group_out_summary.csv`: one station, 20 %, 50 % or a spatial cluster hidden; baselines, Ridge and LightGBM.

## 5_spatial_information

`splearn_per_station.csv`, `splearn_summary.csv`: `+sp` = kriging, IDW and nearest-station values as inputs; `+sp+xy` = also coordinates; `RK` = regression kriging. `splearn_holm_200k.csv`: the 108 tests with 200,000 resamples.

## 6_number_of_stations (Seoul, Slovenia, Beijing)

`sub_strict_runs.csv`, `sub_strict_station.csv`, `sub_strict_summary.csv`: ten random subsets per size. `sub_strict_mechanism.csv`: regressions on possible explanations.

## 7_station_level_and_high_days

| File | Content |
|---|---|
| `station_level_data.csv`, `station_level_results.csv` | Mixed model of the penalty of the 165 stations |
| `station_level_results_7networks.csv` | The same for the first seven networks (82 stations) |
| `exceedance.csv` | Days above 35 µg/m³ detected and false alarms. `nm` = network mean |

## 8_without_station_count_input

| File | Content |
|---|---|
| `ablation_summary.csv`, `ablation_per_station.csv`, `ablation_runs.csv` | Main runs without the input "number of reporting stations", next to the runs with it |
| `sub_strict_no_count.csv` | The experiment of folder 6 without this input |

## 9_data_quality_and_shap (some of the first seven networks)

| File | Content |
|---|---|
| `stuck_sensitivity.csv`, `stuck_counts.csv` | Values counted as frozen after 12, 24 or 48 identical hours, and the effect on the results |
| `seoul_flagged_scoring.csv` | Seoul with flagged readings kept: Ridge, network mean and median scored on all test readings and on normal-status readings only |
| `shap_cases.csv` | SHAP values at five stations where the models fail |

## figures

Figures written by `code/4_tables_figures/`.
