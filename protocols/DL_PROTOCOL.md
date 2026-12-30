# Protocol for the recurrent models (LSTM, BiLSTM, GRU)
Written on 29 December 2026, before any test-period result of these models was computed.

- **Task**: unchanged. Estimate PM2.5 at station s and hour t (same hour, not a forecast) without any pollutant reading from s.
- **Input**: the window of 24 hourly steps t-23 ... t. Every step holds exactly the features of the tabular models:
  mean, median, min, max, s.d. and count of the OTHER stations' PM2.5, weather at s, calendar terms. No reading of s, no hour after t
  (BiLSTM reads the same past window in both directions), no coordinates.
- **Strict leave-one-station-out**: station s is dropped from the raw table before the network summaries of the training stations are built,
  so it enters no target, sequence, imputation value or scaling constant of the unseen model.
- **Split, rows, cleaning**: identical to run_full.py. A row needs an observed target and at least one other station at hour t.
- **Missing inputs**: training median, then standardisation (both from the fitting part of the training period), as for Ridge and MLP.
- **Models**: one recurrent layer, 64 hidden units (per direction for BiLSTM), final hidden state(s) -> linear output.
  Adam, learning rate 1e-3, batch 512, MSE on the standardised target, gradient norm clipped at 1, at most 60 epochs.
- **Early stopping**: chronologically last 15 % of the training period, patience 5 epochs, best weights restored. The test period is used for no choice.
- **Training rows**: random sample of at most 80,000 (Beijing, Delhi, HCMC, Bengaluru, Hyderabad) or 40,000 (Seoul, Slovenia), the caps of the MLP.
- **Seeds**: 42, 43, 44; RMSE averaged over seeds, as in the main runs.
- **No hyperparameter search.** The values above are fixed in advance and equal for all networks.
- **Tests**: effect = station mean of RMSE_model / RMSE_baseline - 1, +-2 % equivalence margin, station bootstrap (5,000), as in tost_holm.py.
  Primary family: all comparisons of the three recurrent models against NetworkMedian and the best baseline.
  Robustness: one Holm family with Ridge, LightGBM and MLP added.
