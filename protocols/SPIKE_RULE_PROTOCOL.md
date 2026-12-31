# One rule for isolated impossible readings in all twelve networks

Written 2026-12-30 16:41 UTC, before any rerun with this rule.

## Why
The rule was first written on 29 December 2026 for Portland only (NEW_NETWORKS_PROTOCOL_4.md, Amendment 1), before any result for Portland.
An audit of the finished paper on 30 December 2026 found readings of the same kind in Bengaluru, Hyderabad and Beijing, which had not been filtered.
The audit had already seen the effect on the median, Ridge and LightGBM (seed 42) in Bengaluru, and on the median in Hyderabad and Beijing.
The rule is therefore not blind for these networks. Its two thresholds are those of Portland and are not changed.

## Rule
A PM2.5 value above 500 ug/m3 is set to missing when the median of the other stations of the network at the same hour is below 50 ug/m3.

- It is applied once to each of the twelve networks, to training and test periods alike, on the hourly grid, before the frozen-run rule.
  (Bengaluru and Hyderabad: after it, because their files are stored with the frozen-run rule already applied. Checked below to make no difference.)
- "Other stations" are the stations included in the network. An hour without any other reading is left unchanged.
- The removed value is used neither as a target nor as an input, in training or in testing.
- The variant "Seoul, flagged kept" of the data-quality table stays unfiltered, because its purpose is to keep faulty readings.
- Station selection is not changed; the 60 % coverage rule is checked again with the values removed.

## Reruns
Every analysis of a network in which at least one value is removed, with the same code, seeds and settings as before: five baselines, Ridge, LightGBM, MLP,
LSTM, BiLSTM, GRU, GCN, GAT, GAT-24h, 20 % / 50 % / cluster hidden, spatial inputs, runs without the station count, and for Beijing also the smaller
subsets and the frozen-run thresholds. Then every test, correlation and table over the twelve networks.
Results of networks without removed values are kept. All results are reported whatever the outcome.
