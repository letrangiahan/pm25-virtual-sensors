# Protocol for the graph neural networks (GCN, GAT, GAT-24h)
Written on 29 December 2026, before any GNN was trained and before any test-period result of a GNN was computed.
The test results of all earlier models (baselines, Ridge, LightGBM, MLP, LSTM, BiLSTM, GRU) were already known.

- **Task**: unchanged. PM2.5 at station s and hour t (same hour, not a forecast) without any pollutant reading from s.
- **Graph**: one graph per (target, hour). Nodes = target + the other stations. Edges carry the distance in km between stations.
  A station without a reading sends no message. The target's own PM2.5 is removed from its node, in training as in testing.
- **Node inputs**: PM2.5 (none for the target), observed flag, target flag, weather at the node, calendar terms.
  No latitude/longitude, no station identity, no count of reporting stations: only distances, so the model applies to a new site.
- **Models** (all: two message-passing layers, 64 units, ReLU, separate weight for the node itself):
  - GCN: neighbours averaged with Gaussian weights exp(-(d/l)^2), l = s.d. of the pairwise distances of the training stations
    (idea of kriging convolutional networks, KCN).
  - GAT: weights learned by attention, 4 heads of 16, score = LeakyReLU(a.h_i + b.h_j + c.log distance).
  - GAT-24h: GAT whose nodes hold PM2.5 of the 24 hours t-23...t with an observed flag for each hour
    (window as node feature, as in inductive GNN kriging, IGNNK).
- **Output**: weighted mean of the neighbours' readings at t (weights of the last layer) + linear correction from the target's state.
- **Strict leave-one-station-out**: s is deleted from the raw table first, so it enters no target, node, edge, length scale,
  imputation value or scaling constant of the unseen model.
- **Everything else as for the recurrent models**: same rows, split, cleaning, training-row sample and caps, chronologically last 15 % for
  early stopping, patience 5, at most 60 epochs, best weights restored, Adam 1e-3, batch 512, MSE on the standardised target,
  gradient norm 1, seeds 42/43/44 (RMSE averaged over seeds).
- **No hyperparameter search.** Values equal for all networks. If a run fails technically the bug is fixed and noted; settings are not changed after test results.
- **Tests**: effect = station mean of RMSE_model / RMSE_reference - 1, +-2 % equivalence margin, station bootstrap (5,000), Holm.
  Primary family: three GNNs against NetworkMedian and the best baseline (lowest network-mean RMSE) in every network.
  Secondary, exploratory (own Holm family): three GNNs against (a) kriging, (b) GRU, (c) LightGBM with spatial inputs (+sp).
