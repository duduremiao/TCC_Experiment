# Data

## `sao_leopoldo_covid.csv` — synthetic series (used by the experiments)

This is the file read by `main.py` and the one that produced the results reported in the article.
It is **not** observed data. When this file was created, the download from Brasil.IO in
`prepare_data.py` failed and the script wrote the output of its synthetic fallback
(`_generate_synthetic_fallback`): a Gaussian epidemic curve with noise, deaths fixed at 1% of
cases and calendar labels built as `2020-{month}-{day}` from the day index (hence labels such as
`2020-13-01`; only the `day` column is meaningful).

The transmission rate fitted to this series (β = 0.038665) is therefore used in the article only
as a **high-transmission scenario**, not as a calibration for São Leopoldo, and the comparison
with observed data that appeared in an earlier version of the text was removed.

## `sao_leopoldo_covid_real.csv` — reported series (context only)

Reported COVID-19 cases and deaths for São Leopoldo/RS (IBGE code 4318705), from
21 March 2020 (day 0, first confirmed case) to 20 March 2021, taken from the
covid19br repository (files `cases-brazil-cities-time_2020.csv.gz` and `_2021.csv.gz`):

- W. Cota, "Monitoring the number of COVID-19 cases and deaths in Brazil at municipal and
  federative units level", SciELO Preprints, 2020. doi:10.1590/scielopreprints.362
- https://github.com/wcota/covid19br (municipal data via Brasil.IO and Ministério da Saúde)

Columns: `day`, `date`, `daily_cases`, `cumulative_cases`, `daily_deaths`, `cumulative_deaths`.
Values are reported counts, with no underreporting factor. This file is not read by the code;
it describes the case-study setting.

The reported series is derived from covid19br/Brasil.IO data and is distributed under their
CC BY-SA 4.0 licence; the repository's code licence does not apply to it.
