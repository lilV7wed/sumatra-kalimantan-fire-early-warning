# How the files in `data/` were collected

The raw sources are too large or are APIs, so `data/` holds the aggregates the pipeline reads. They were produced on 2026-12-05 as follows.

## Hotspots -> `firms_viirs_cells_daily.csv`
Source: NASA FIRMS country archive, one CSV per year, VIIRS S-NPP, Indonesia:
`https://firms.modaps.eosdis.nasa.gov/data/country/viirs-snpp/<YEAR>/viirs-snpp_<YEAR>_Indonesia.csv` for 2012-2025.

Filters applied to every row:
- confidence is not `l` (keep nominal `n` and high `h`)
- `type == 0` (presumed vegetation fire)
- Sumatra box: lon 95..109, lat -6..6.2. Kalimantan box: lon 108.6..118.9, lat -4.3..4.5
- aggregate to (acq_date, floor(lat), floor(lon), region): hotspot count and summed FRP

Columns: `date, lat, lon, region (S|K), count, frp_sum` (lat/lon are the south-west corner of the 1-degree cell).
The aggregation was done in the browser while streaming each year's file; re-running it from the raw files with the same filters gives the same table.

## Weather -> `openmeteo_daily.csv`, `weather_sites.csv`
Open-Meteo historical archive API (CC BY 4.0), 2012-01-01..2025-12-31, daily `precipitation_sum`, `temperature_2m_mean`, `relative_humidity_2m_mean`, timezone Asia/Jakarta, at 7 points (see `weather_sites.csv`).

## Climate indices -> `oni_2011_2026.csv`, `dmi_2011_2026.csv`
- ONI: NOAA CPC `oni.ascii.txt` (3-month seasons, anomaly column).
- DMI: NOAA PSL `dmi.had.long.data` (HadISST), monthly, missing = -9999 dropped.
