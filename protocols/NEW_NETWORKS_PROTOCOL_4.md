# US city: rules fixed before any model was run on it
Written 29 December 2026, before the full download of any US candidate. Results of the eleven earlier networks were known.

## Choice of the city (written before the full data were seen; only file counts per day had been looked at)
Candidates: New York, Los Angeles, Chicago, Portland, Seattle, Las Vegas, Philadelphia, Salt Lake City.
Take the city with the most stations that pass rules 2-4 below, provided the values behave like hourly values and not running means
(network median of SD of 1-h change / SD of 24-h change of at least 0.3). Tie: the larger city by population. No model or baseline result is used.

## Rules (as for Bogota, London and Hong Kong)
1. Window 2023-07-01 to 2025-06-30, training before 2024-07-01, test from 2024-07-01.
2. OpenAQ locations with PM2.5 in ug/m3 within 50 km of the city centre. Two locations less than 100 m apart count as one: the one with more readings is kept.
3. Cleaning: negative values missing; identical value (to 0.1) for 24 or more observed hours missing (left in data.csv, masked by the model code).
4. Station included if PM2.5 is observed after cleaning in at least 60 % of hours of the training AND of the test period.
5. Weather: NOAA Global Hourly, the main airport of the city, one series for all stations; a column missing in more than 50 % of hours is dropped.
6. Time: local standard time all year.
7. Models, seeds and hyperparameters as in the main study; row cap 40,000 with 20 or more stations, otherwise 80,000.
8. Reported whatever the outcome.

## Result of the choice (29 December 2026, no model run yet)
Stations passing: Portland 17, New York 15, Chicago 13, Seattle 13, Las Vegas 13, Salt Lake City 11, Los Angeles 9, Philadelphia 8.
Portland is taken: 17 stations, ratio 0.34, no pair closer than 100 m. Weather: Portland International Airport (726980).

## Amendment 1 (same day, before any baseline or model result for Portland)
Two Portland stations hold isolated impossible readings in the test period: 985.0 for one hour at L1526 (3 June 2025), and 642.2 for three hours in a row
at L8563 (20 October 2024). The frozen-run rule (24 hours) does not catch them, and a few such hours would dominate the RMSE of the station.
Extra cleaning rule for this network: a value above 500 ug/m3 is set to missing when the median of the other stations at the same hour is below 50 ug/m3.
The removed values are listed in Portland/removed_spikes.csv. The four other new networks have no value above 500 at an included station.
