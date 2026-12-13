# Dataset statement

This study uses only public data. No personal or human-subject data are used, and no raw data are redistributed in this repository.

## Traffic and incident data

- Source: the TraffiDent dataset, released as XTraffic (Gou et al., NeurIPS 2025 Datasets and Benchmarks Track, doi:10.52202/085713-2796), built from the Caltrans Performance Measurement System (PeMS) and the California Highway Patrol (CHP) incident log.
- Access: Kaggle, https://www.kaggle.com/datasets/gpxlcj/xtraffic
- Licence: CC BY-NC 4.0 (non-commercial use with attribution).
- Files used: `year_2023/2023_p01.npy` to `2023_p12.npy`, `node_order.npy`, `sensor_meta_feature.csv` and `incidents_y2023.csv`.
- Content used: 5 min flow, occupancy and speed for the mainline sensors of three regions in 2023, namely Orange County (Caltrans District 12, 990 sensors), the East Bay counties of Alameda and Contra Costa (District 4, 1,016 sensors) and Los Angeles County (District 7, 1,769 sensors after removing 2 sensors without coordinates), with 105,120 intervals per sensor. The fogs use the 294,144 CHP incidents within 5 km of the regional sensors.

## Weather data

- Source: NOAA Integrated Surface Database (ISD), global-hourly records for 2023.
- Access: https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database
- Licence: public domain (U.S. Government work).
- Stations: the airport stations listed in `data_prep/noaa_stations.csv` (three to five per region after removing part-time stations).
- Fields used: temperature, dew point, visibility, wind speed and hourly precipitation.

## Preparation

1. Download the XTraffic files listed above into `data/raw/traffident/`.
2. For each month run `python data_prep/extract_month.py <month.npy> data/raw/traffident`.
3. Put the NOAA CSV (columns STATION, DATE, REPORT_TYPE, TMP, DEW, VIS, WND, AA1, AA2) and `noaa_stations.csv` in `data/raw/noaa_weather/`.
4. Run `python data_prep/build_region.py <orange|eastbay|la> 1 12 .` for each region. Each run writes `data/processed/<region>_2023_m01-12.npz` and quality-control summaries.

Missing readings (0.12% of the data in Orange County and the East Bay, 0.96% in Los Angeles County) are filled by linear interpolation for gaps of up to 1 h and by the sensor's mean for the same time of day and day type otherwise. Filled values are excluded from every error metric. Each region is split in time into 70% training, 10% validation and 20% test data.

## Derived results

`results/` holds the summary results of the finished campaign (per-run test metrics, validation curves, per-sensor test statistics, the learning-rate selection and the payload and latency table). They contain no raw readings and can be shared under the MIT licence of the code, with attribution of the data sources above.
