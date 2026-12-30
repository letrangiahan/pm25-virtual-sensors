# Ablation: the input "number of reporting stations" (net_n) removed
Written 29 December 2026, before any of these runs, after the main results of all models were known.
- Question: how much of the unseen-station penalty comes from the count, and does any verdict against the best baseline change?
- Everything as in the main runs (strict leave-one-station-out, settings, seeds, row caps, cleaning, splits); only `net_n` is dropped from the inputs, in the seen and the unseen models.
- Tabular models (Ridge, LightGBM, MLP): all 11 networks, all seeds (42, 43, 44).
- Recurrent models: Bogota (the network where the count was shown to matter) with LSTM, BiLSTM, GRU and all three seeds.
  In the other ten networks GRU only (the most accurate recurrent model in nine of eleven networks), seed 42, compared with the main GRU run of seed 42.
- Tests: difference against the best no-training baseline by station bootstrap (5,000 resamples), Holm over the comparisons of the ablation. Exploratory; the main results stay as specified.
