# Does an Air-Quality Model Work Where It Has Never Measured?

Code, results and web demo of the paper *"Does an Air-Quality Model Work Where It Has Never Measured? Evaluating PM2.5 Virtual Sensors at Unseen Monitoring Stations"*.

**Web demo:** https://hanguyen2711.github.io/pm25-virtual-sensors/

## The question

A virtual sensor estimates PM2.5 at a place without a monitor, from the readings of other stations and the weather. Such models are often tested at stations they were trained on. We hide one station at a time, remove it from the training targets **and** from every training input, and measure how well the models work there.

- **Data:** 12 public hourly networks with 165 stations: Seoul, Slovenia, Beijing, Hyderabad, Delhi, Bengaluru, Ho Chi Minh City (HCMC), London, Hong Kong, Bogotá, Oslo and Portland.
- **Nine learned models:** Ridge, LightGBM, MLP; the recurrent LSTM, BiLSTM, GRU; the graph networks GCN, GAT, GAT-24h.
- **Five baselines without training:** network mean, network median, nearest station, inverse-distance weighting (IDW), ordinary kriging.

## Main results

1. **No learned model was significantly better than the best baseline in any network.** The best baseline is kriging in eight networks, IDW in Delhi, and the median in Hyderabad, Bengaluru and HCMC.
2. **Many were significantly worse** (Holm-corrected station bootstrap):

   | Models | Significantly worse than the best baseline | Result file |
   |---|---|---|
   | Ridge, LightGBM, MLP | 24 of 36 comparisons | `results/1_one_station_hidden/tost_holm.csv` |
   | LSTM, BiLSTM, GRU | 28 of 36 | `results/2_recurrent_models/dl_tost_holm.csv` |
   | GCN, GAT, GAT-24h | 13 of 36 | `results/3_graph_models/gnn_tests.csv` |

3. **Error rises at a hidden station**, by 0–5 % for Ridge, up to 18 % for LightGBM, up to 31 % for the recurrent and up to 14 % for the graph models. With half of the stations hidden, the Ridge penalty reaches 23 %, and 29 % with a whole cluster hidden.
4. **The penalty grows when a model learns from fewer stations** (controlled experiment in Seoul, Slovenia and Beijing).
5. **Spatial information helps, but not beyond kriging:** with it, the tabular models caught up with kriging in the eight larger networks and did not overtake it.

RMSE at unseen stations (µg/m³), mean over the stations of each network; the lowest value of the row is bold:

| Network (stations) | Mean | Median | Nearest | IDW | Kriging | Ridge | LightGBM | MLP | LSTM | BiLSTM | GRU | GCN | GAT | GAT-24h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Seoul (25) | 6.16 | 6.27 | 7.17 | **5.69** | **5.69** | 6.16 | 6.24 | 6.25 | 6.36 | 6.46 | 6.40 | 5.80 | 5.74 | 5.76 |
| Slovenia (21) | 5.25 | 5.31 | 5.41 | 4.61 | **4.59** | 5.33 | 5.39 | 5.46 | 5.69 | 5.53 | 5.38 | 5.19 | 4.73 | 4.95 |
| London (20) | 3.69 | 3.66 | 4.13 | 3.52 | **3.48** | 3.65 | 3.84 | 3.72 | 3.84 | 4.00 | 3.81 | 3.55 | 3.56 | 3.57 |
| Hong Kong (18) | 5.11 | 5.10 | 5.82 | 5.06 | **4.76** | 5.09 | 5.74 | 5.22 | 5.59 | 5.57 | 5.38 | 5.05 | 5.09 | 5.57 |
| Portland (17) | 2.81 | 2.79 | 3.22 | 2.67 | **2.65** | 2.78 | 2.95 | 2.91 | 3.31 | 3.73 | 2.98 | 2.77 | 2.71 | 2.76 |
| Bogotá (15) | 8.19 | 8.22 | 11.23 | 8.23 | **8.15** | 8.20 | 8.84 | 8.62 | 10.53 | 10.56 | 10.46 | 8.28 | 8.47 | 9.35 |
| Oslo (13) | 5.52 | 5.51 | 6.46 | 5.43 | **5.05** | 5.45 | 5.54 | 5.49 | 5.55 | 5.61 | 5.51 | 5.20 | 5.47 | 5.48 |
| Beijing (12) | 28.84 | 29.44 | 26.94 | 22.96 | **21.72** | 28.80 | 28.41 | 27.73 | 26.79 | 27.63 | 26.59 | 23.61 | 23.23 | 22.80 |
| Hyderabad (6) | 15.40 | 14.66 | 17.54 | 15.18 | 15.03 | **14.54** | 14.84 | 16.73 | 15.98 | 15.97 | 15.90 | 14.77 | 15.53 | 15.76 |
| Delhi (6) | 22.89 | 22.91 | 25.81 | **22.31** | 22.47 | 24.38 | 23.87 | 25.15 | 28.06 | 30.41 | 25.34 | 24.79 | 25.64 | 24.68 |
| Bengaluru (6) | 36.40 | 31.08 | 46.23 | 37.77 | 36.43 | 31.64 | 31.57 | **31.01** | 31.89 | 31.84 | 31.39 | 31.35 | 31.47 | 31.24 |
| HCMC (6) | 10.65 | **10.40** | 13.21 | 11.05 | 10.62 | 10.55 | 12.91 | 11.16 | 11.21 | 11.62 | 11.49 | 11.59 | 11.19 | 11.03 |

![Penalty and gap to the best baseline as more stations are hidden](results/figures/fig5_groupout.png)

*Top: how much the error of Ridge rises when 1 station, 20 %, 50 % or a whole cluster of stations is hidden. Bottom: best of Ridge and LightGBM against the best baseline (above 0 = worse).*

## Where to find what

| Folder | Content |
|---|---|
| [`index.html`](index.html) | Web demo |
| [`DATA.md`](DATA.md) | Links to the datasets, licences, how stations were selected and cleaned |
| [`code/`](code) | 1 data, 2 models, 3 analysis, 4 tables and figures, in the order of the work |
| [`results/`](results) | One folder per experiment (list below) and the figures of the paper |
| [`data/`](data) | HCMC file used by the demo; `stations/`: station lists with coordinates and data coverage |
| [`protocols/`](protocols) | Rules and predictions written down before the runs, with write times and SHA-256 hashes |

| Results | Tables of the paper | Content |
|---|---|---|
| `1_one_station_hidden/` | 1, 3, 4, 8, 9, 15, 16 | Main comparison: baselines, Ridge, LightGBM, MLP, tests, MAE and bias of all models |
| `2_recurrent_models/` | 12 | LSTM, BiLSTM, GRU |
| `3_graph_models/` | 13 | GCN, GAT, GAT-24h |
| `4_several_stations_hidden/` | 5 | 20 %, 50 % or a spatial cluster hidden (Ridge, LightGBM) |
| `5_spatial_information/` | 10 | Tabular models given kriging, IDW and nearest-station values, coordinates, or combined with kriging of the residuals |
| `6_number_of_stations/` | 6 | Smaller random subsets of the stations (Seoul, Slovenia, Beijing) |
| `7_station_level_and_high_days/` | 14 | Which stations fail; detection of days above 35 µg/m³ |
| `8_without_station_count_input/` | 11 | Runs without the input "number of reporting stations" |
| `9_data_quality_and_shap/` | 7 | Frozen-sensor threshold of 12, 24 and 48 hours; SHAP case studies |

[`results/README.md`](results/README.md) explains every file.

## Web demo

`index.html` opens in any browser without a server (only the map background needs an internet connection). The user hides one of the six stations in HCMC; Ridge is then retrained in the browser on the other five, with the same cleaning, features and strict protocol as `run_full.py --strict`. The hourly curves of LightGBM, MLP, LSTM, BiLSTM, GRU, GCN, GAT and GAT-24h for the hidden station are precomputed. The page also shows the results of the nine learned models in the twelve networks (165 stations).

## Check the numbers

These commands need only the files in this repository and take a few minutes:

```bash
pip install -r requirements.txt
python code/4_tables_figures/paper_tables.py out                 # tables of the paper (LaTeX), except the SHAP table
python code/3_analysis/tost_tabular.py 5000 out/tost.csv         # = tost_holm.csv
python code/3_analysis/pooled_tests.py out/pooled.csv            # = pooled_tests_200k.csv
python code/3_analysis/mae_tests.py out/mae.csv                  # = mae_tests.csv
python code/3_analysis/network_correlations.py out               # = network_correlations.csv
python code/3_analysis/subsample_no_count_summary.py
python code/3_analysis/ablation_summary.py results/8_without_station_count_input/ablation_runs.csv out/ablation
python code/4_tables_figures/fig_groupout.py results/4_several_stations_hidden/group_out_summary.csv out/fig5_groupout.png
```

## Run everything again

This needs the raw data ([DATA.md](DATA.md)) and several days on a normal computer. Every script explains its arguments in its first lines. Set `AIR_DATA` to a data folder laid out like this:

```
$AIR_DATA/bj/inner/PRSA_Data_20130301-20170228/PRSA_Data_*.csv
$AIR_DATA/seoul2/Measurement_info.csv, Measurement_station_info.csv
$AIR_DATA/delhi/bzhzr9b64v-1/*_Hourly.csv
$AIR_DATA/hcm/The HelthyAir Dataset Outdoor Air Quality in Ho Chi Minh City, Vietnam/Air Quality Ho Chi Minh City.csv
$AIR_DATA/slo/E*.csv
$AIR_DATA/india/sel/city_Bengaluru.csv, city_Hyderabad.csv      (written by india_select.py)
$AIR_DATA/meta/stations.csv, stations_india.csv, stations_slovenia.csv
      (= station_metadata.csv, station_metadata_india.csv, station_metadata_slovenia.csv in data/stations/)
$AIR_DATA/extra/<Net>/data.csv, stations.csv, network.json      (London, HongKong, Bogota, Oslo, Portland; written by build_new_networks.py)
```

**1. Data of the five OpenAQ networks** (no account needed)

```bash
python code/1_data/download_new_networks.py raw
python code/1_data/build_new_networks.py raw $AIR_DATA/extra
```

**2. Models.** Run one queue at a time; finished parts are skipped when a script is started again.

```bash
bash code/2_models/queue_strict.sh            # first seven networks: Ridge, LightGBM, MLP
bash code/2_models/queue_phase.sh             # several stations hidden, smaller subsets
bash code/2_models/queue_splearn.sh           # spatial information
bash code/2_models/queue_new_networks.sh      # the same main runs for the five OpenAQ networks
ALL="Beijing Seoul Slovenia Delhi HCMC Bengaluru Hyderabad Bogota London HongKong Oslo Portland"
python code/2_models/test_dl_leakage.py HCMC Delhi Oslo      # hidden station and future hours change no prediction
python code/2_models/test_gnn_leakage.py Oslo
python code/2_models/dl_sequence.py --out results_dl --nets $ALL
python code/2_models/gnn.py --out results_gnn --nets $ALL
python code/2_models/baseline_hourly.py results_base $ALL
python code/2_models/ablation_no_count.py results_no_count
python code/2_models/subsample_no_count.py results_subs_no_count
```

**3. Analysis.** `code/3_analysis/` holds one script per result file: `tost_holm.py`, `tost_tabular.py`, `dl_compare.py`, `gnn_compare.py` and `mae_tests.py` for the tests; `merge_networks.py`, then `analyze_full.py`, for the main summary; `group_summary.py`, `splearn_summary.py`, `subsample_strict_summary.py`, `station_level_all.py` and `ablation_summary.py` for the other experiments.

**4. Tables and figures**

```bash
python code/4_tables_figures/paper_tables.py tables
python code/4_tables_figures/paper_figures.py $AIR_DATA/seoul2/Measurement_station_info.csv figures
```

## Notes

- **Not included:** raw data other than the HCMC file, because the licences of the OpenAQ providers differ and the other datasets are available at their sources; and the hourly predictions, because of their size. The scripts write them again.
- **Group and cluster hiding** was run for Ridge and LightGBM only.
- **Bootstrap intervals** depend on the order of networks and stations, so a rerun can move them slightly. In the spatial-information tests, 27 of 108 comparisons are significantly worse with 5,000 resamples and 32 or 33 with 200,000; none is better in either case.
- **Graph networks:** `gnn.py` is a faster rewrite made during the runs. HCMC, Delhi, Bengaluru, Hyderabad, Oslo and ten parts of Bogotá were computed with the first version, which gives identical GCN predictions and GAT predictions that differ only by rounding.
- **Protocols:** the selection rules of the Indian and OpenAQ networks were fixed before any model was run on them. The predictions written down for the Indian cities were made under an earlier, non-strict version of the protocol. The dated protocols of Oslo and Hong Kong are not included here; their rules are in [DATA.md](DATA.md).
- **Licence:** the code is under the MIT licence; each dataset keeps the licence of its source.
