# New networks (Bogota, London): rules fixed before any model was run
Written 29 December 2026, after checking data availability and data quality, before computing any baseline or model result.

## Source
OpenAQ open-data archive (s3://openaq-data-archive, records/csv.gz), PM2.5 in ug/m3, stationary government monitors.
Weather: NOAA Global Hourly (ISD), El Dorado airport (802220) for Bogota and Heathrow airport (037720) for London.

## Why these two
The seven current networks are all in Asia and Europe and four of them have six stations. Candidates needed hourly PM2.5,
coordinates, more than 10 stations and two complete years. Bogota adds South America and high altitude; London adds a large network.
**Bangkok (73 locations) was rejected**: its OpenAQ values behave like a 24-hour running mean, not hourly values
(median lag-1 autocorrelation 0.999, almost no daily cycle).

## Selection rules
1. Window: 2023-07-01 00:00 to 2025-06-30 23:00. Training: before 2024-07-01. Test: from 2024-07-01 (one full year).
2. Location within 50 km of the city centre (Bogota 4.65, -74.10; London 51.50, -0.10).
3. One monitoring programme per network. Bogota: city network RMCAB (the separate "Bogota" location, id 9628, is excluded).
   London: borough-named sites (location ids 225xxx-230xxx). The national-network sites (ids below 3000) are excluded, because most of
   their values in OpenAQ also behave like running means (SD of 1-h change / SD of 24-h change mostly 0.09-0.22; 0.23 or more at the borough sites).
4. A station is included if PM2.5 is observed after cleaning in at least 60 % of the hours of the training period AND of the test period
   (same rule as for India).
5. Cleaning as in the main study: negative values missing; identical value (to 0.1) for 24 or more observed hours missing.
   data.csv keeps the frozen runs, because the model code masks them itself; the coverage in rule 4 is computed after masking.
6. Time: Bogota local time (UTC-5); London GMT all year (no daylight-saving shift).
7. Weather is one series per city (temperature, dew point, sea-level pressure, wind speed, wind direction as sin/cos), the same for every
   station, observation nearest to the hour within 30 minutes. The temperature measured at some Bogota stations is not used: it is missing at others,
   so the missing pattern would reveal the station identity.
8. Models, seeds, hyperparameters and tests as in the main study; MLP cap 80,000 rows for Bogota, 40,000 for London (large network, as Seoul and Slovenia).
9. Both networks are reported whatever the outcome.

## Amendment 1 (29 December 2026, after building the files, still before any baseline or model result)
Sea-level pressure is missing in 99.9 % of hours at El Dorado airport, so `pres` is not used for Bogota. London keeps all six weather columns.
Result of the selection: Bogota 15 of 15 candidate stations, London 20 of 35.
