# Datasets

**Study:** *Does an Air-Quality Model Work Where It Has Never Measured? Evaluating PM2.5 Virtual Sensors at Unseen Monitoring Stations*

The study uses public hourly PM2.5 data from 165 stations in 12 monitoring networks. Click a dataset name below to open its original download page.

## Quick links

| # | Network | Stations | Period | Dataset (click to open) | DOI |
|---|---|---|---|---|---|
| 1 | Beijing, China | 12 | 2013–2017 | [UCI: Beijing Multi-Site Air Quality](https://archive.ics.uci.edu/dataset/501) | [10.24432/C5RK5G](https://doi.org/10.24432/C5RK5G) |
| 2 | Seoul, South Korea | 25 | 2017–2019 | [Kaggle: Air Pollution in Seoul](https://www.kaggle.com/datasets/bappekim/air-pollution-in-seoul) | – |
| 3 | Delhi, India | 6 | 2018–2019 | [Mendeley: Delhi Multi-Site Air-Quality Data Set](https://data.mendeley.com/datasets/bzhzr9b64v) | [10.17632/bzhzr9b64v](https://doi.org/10.17632/bzhzr9b64v) |
| 4 | Ho Chi Minh City, Vietnam | 6 | 2021–2022 | [Mendeley: The HealthyAir Dataset](https://doi.org/10.17632/pk6tzrjks8.1) | [10.17632/pk6tzrjks8.1](https://doi.org/10.17632/pk6tzrjks8.1) |
| 5 | Slovenia | 21 | 2024–2025 | [Mendeley: Air quality dataset (Vrbančič), V2](https://data.mendeley.com/datasets/p86hnykz3d) | [10.17632/p86hnykz3d.2](https://doi.org/10.17632/p86hnykz3d.2) |
| 6–7 | Bengaluru and Hyderabad, India | 6 + 6 | 2018–2019 | [Kaggle: Air Quality Data in India (2015–2020)](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india) | – |
| 8 | London, UK | 20 | 07/2023–06/2025 | [OpenAQ archive](https://registry.opendata.aws/openaq/), [sample file](https://openaq-data-archive.s3.amazonaws.com/records/csv.gz/locationid=225705/year=2025/month=01/location-225705-20250115.csv.gz), borough-named sites | – |
| 9 | Hong Kong | 18 | 07/2023–06/2025 | [OpenAQ archive](https://registry.opendata.aws/openaq/), [sample file](https://openaq-data-archive.s3.amazonaws.com/records/csv.gz/locationid=233335/year=2025/month=01/location-233335-20250115.csv.gz) | – |
| 10 | Bogotá, Colombia | 15 | 07/2023–06/2025 | [OpenAQ archive](https://registry.opendata.aws/openaq/), [sample file](https://openaq-data-archive.s3.amazonaws.com/records/csv.gz/locationid=10490/year=2025/month=01/location-10490-20250115.csv.gz), city network [RMCAB](https://ambientebogota.gov.co/estaciones-rmcab) | – |
| 11 | Oslo region, Norway | 13 | 09/2023–08/2025 | [OpenAQ archive](https://registry.opendata.aws/openaq/), [sample file](https://openaq-data-archive.s3.amazonaws.com/records/csv.gz/locationid=10495/year=2025/month=01/location-10495-20250115.csv.gz) | – |
| 12 | Portland, USA | 17 | 07/2023–06/2025 | [OpenAQ archive](https://registry.opendata.aws/openaq/), [sample file](https://openaq-data-archive.s3.amazonaws.com/records/csv.gz/locationid=1064/year=2025/month=01/location-1064-20250115.csv.gz) | – |

The OpenAQ page only describes the archive; the readings are one small file per station and day. Each *sample file* above is one station on 15 January 2025 (`.csv.gz`: unzip it to get a CSV with hourly `pm25` rows). For another station or day, change the location id (listed in [`openaq_station_coverage.csv`](data/stations/openaq_station_coverage.csv), without the letter L) and the date in the address.

Weather for networks 8–12 comes from [NOAA Global Hourly (ISD)](https://registry.opendata.aws/noaa-isd).

## How to download

- **UCI (1):** open the page and click *Download*; unzip `PRSA2017_Data_20130301-20170228.zip`.
- **Mendeley (3, 4, 5):** open the page and click *Download All*. No account needed.
- **Kaggle (2, 6–7):** sign in with a free Kaggle account, then click *Download*.
- **OpenAQ and NOAA (8–12):** run `python code/1_data/download_new_networks.py raw` and `python code/1_data/build_new_networks.py raw $AIR_DATA/extra`. No account needed.

## Files used from each dataset

| # | Files | What we use |
|---|---|---|
| 1 | `PRSA_Data_*.csv` (one file per station) | PM2.5 and weather (temperature, pressure, dew point, rain, wind) |
| 2 | `Measurement_info.csv`, `Measurement_station_info.csv` | PM2.5 with instrument status, station coordinates |
| 3 | `*_Hourly.csv` | PM2.5 and weather |
| 4 | `Air Quality Ho Chi Minh City.csv` | PM2.5, temperature, humidity |
| 5 | `E403.csv` … `E804.csv` (one file per station) | PM2.5 and weather |
| 6–7 | `station_hour.csv`, `stations.csv` | PM2.5 of 12 stations (6 per city) selected with rules fixed before modelling |
| 8–12 | OpenAQ daily files of the locations in `data/stations/openaq_station_coverage.csv`; NOAA yearly files of one weather station per city | PM2.5; temperature, dew point, sea-level pressure, wind speed and direction |

## Cleaning of all networks

1. **Isolated spikes:** a PM2.5 value above 500 µg/m³ is set to missing when the median of the other stations at that hour is below 50. One rule for all twelve networks, applied by `regularize` in `code/2_models/pilot.py`:

| Network | Values removed | Training period | Test period |
|---|---:|---:|---:|
| Bengaluru (KA002, KA003, KA009) | 90 | 60 | 30 |
| Beijing (Aotizhongxin, Nongzhanguan, Shunyi) | 4 | 4 | 0 |
| Portland | 4 | 0 | 4 |
| Hyderabad (TG005) | 1 | 0 | 1 |
| Other eight networks | 0 | 0 | 0 |

The values are listed in `data/stations/removed_spikes_*.csv`. The rule was written for Portland before any result there, and extended to the other networks on 30 December 2026, after an audit had found the same kind of values. The affected networks were then run again; [`protocols/SPIKE_RULE_PROTOCOL.md`](protocols/SPIKE_RULE_PROTOCOL.md) says what was already known at that time.

2. **Frozen sensors:** a value that stays identical (to 0.1) for 24 or more observed hours is set to missing. In Seoul the instrument status codes of the dataset are used instead.
3. **Negative values** are set to missing in Seoul, Bengaluru, Hyderabad and networks 8–12.

## Networks 8–12: selection and preparation

The rules were fixed before any model was run on these networks. For Portland, one cleaning rule was added after the data were seen and before any baseline or model result (rule 1 above).

| | London | Hong Kong | Bogotá | Oslo region | Portland |
|---|---|---|---|---|---|
| Training period | 07/2023–06/2024 | 07/2023–06/2024 | 07/2023–06/2024 | 09/2023–08/2024 | 07/2023–06/2024 |
| Test period | 07/2024–06/2025 | 07/2024–06/2025 | 07/2024–06/2025 | 09/2024–08/2025 | 07/2024–06/2025 |
| Stations selected / candidates | 20 / 35 | 18 / 18 | 15 / 15 | 13 / 19 | 17 / 19 |
| Weather station (NOAA id) | Heathrow (037720) | Hong Kong Int. Airport (450070) | El Dorado (802220) | Oslo-Blindern (014920) | Portland Int. Airport (726980) |
| Time used | GMT all year | UTC+8 | UTC−5 | UTC+1 all year | UTC−8 all year |

- Candidates lie within 50 km of the city centre. A station is kept if PM2.5 is present after cleaning in at least 60 % of the hours of the training period and of the test period.
- London: only borough-named sites (OpenAQ ids 225000 and above). The national-network sites were excluded because most of their OpenAQ values behave like running means, not hourly values. The operator is not named in the files.
- Bogotá: the separate "Bogota" location (id 9628) is excluded.
- Portland: chosen from eight US cities as the one with the most stations passing the coverage rule (17; New York had 15). Locations less than 100 m apart would count as one; there were none.
- Portland: only two station-days of the test period are above 35 µg/m³.
- Weather is one series per city, the observation nearest to the hour within 30 minutes. A column missing in more than half of the hours is dropped (pressure in Bogotá). Pressure is missing in 30 % of the hours in Hong Kong.
- Oslo has few readings in October to December 2023, and its weather series ends one week before the test period does.
- The OpenAQ files do not document the instruments.

## Station coordinates

The datasets of Beijing, Delhi, Ho Chi Minh City, Slovenia, Bengaluru and Hyderabad do not contain coordinates; we took them from these sources:

| Network | Source of coordinates |
|---|---|
| Seoul | Included in the Seoul dataset (`Measurement_station_info.csv`) |
| Beijing | Supplement of Foreback et al., *Atmospheric Chemistry and Physics* 22, 11089–11104 (2022), [doi:10.5194/acp-22-11089-2022](https://doi.org/10.5194/acp-22-11089-2022) |
| Ho Chi Minh City | Rakholia et al., *Data in Brief* 46, 108774 (2023), [doi:10.1016/j.dib.2022.108774](https://doi.org/10.1016/j.dib.2022.108774) |
| Delhi, Bengaluru, Hyderabad | Central Pollution Control Board, [list of CAAQMS stations (PDF)](https://app.cpcbccr.com/ccr_docs/caaqms_list_All_India.pdf) |
| London, Hong Kong, Bogotá, Oslo, Portland | Included in the OpenAQ files (`data/stations/station_metadata_openaq.csv`) |
| Slovenia | Table 3 of Vrbančič et al., *Electronics* 15(11), 2470 (2026), [doi:10.3390/electronics15112470](https://doi.org/10.3390/electronics15112470) |

## Notes

- Licences and terms of use are those on each source page. Datasets 3, 4 and 5 are published under CC BY 4.0.
- OpenAQ (8–12): the licence varies by data provider, so the readings are not copied into this repository. OpenAQ was accessed on 29 December 2026 from https://registry.opendata.aws/openaq.
- NOAA: open to the public, can be used as desired; NOAA asks for attribution.
- The only raw data file in this repository is `data/Air Quality Ho Chi Minh City.csv` (dataset 4, CC BY 4.0), used by the demo.
- Cleaning, train/test split and the experiments are documented in the code and in `protocols/`.
- Sources accessed in December 2026.
