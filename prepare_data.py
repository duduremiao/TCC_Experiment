"""
prepare_data.py — Série real de COVID-19 de São Leopoldo/RS

Fonte: W. Cota, "Monitoring the number of COVID-19 cases and deaths in
Brazil at municipal and federative units level", SciELO Preprints (2020),
doi:10.1590/scielopreprints.362 — repositório github.com/wcota/covid19br
(arquivos cases-brazil-cities-time_2020.csv.gz e _2021.csv.gz).
Município: São Leopoldo/RS, código IBGE 4318705.

Período: dia 0 = 2020-03-21 (primeiro caso confirmado) até 2021-03-20 (365 dias).
Os valores são os casos e óbitos NOTIFICADOS (sem fator de subnotificação).

A série é usada apenas como contexto descritivo do município. Ela NÃO é
usada para calibrar o β do Covasim (ver README, seção "Correções").

Se o download falhar, o script termina com erro. Não há mais fallback
sintético: a versão anterior gravava dados sintéticos no mesmo arquivo
quando o download falhava, o que tornava impossível distinguir as duas origens.

Uso:
    python prepare_data.py
"""

import os
import sys
import pandas as pd

IBGE_ID = 4318705
START = '2020-03-21'
N_DAYS = 365
OUTPUT_FILE = 'data/sao_leopoldo_covid_real.csv'
URLS = [
    'https://raw.githubusercontent.com/wcota/covid19br/master/cases-brazil-cities-time_2020.csv.gz',
    'https://raw.githubusercontent.com/wcota/covid19br/master/cases-brazil-cities-time_2021.csv.gz',
]


def download_and_prepare(output_path=OUTPUT_FILE):
    frames = []
    for url in URLS:
        print(f"  Baixando {url}")
        df = pd.read_csv(url, compression='gzip',
                         usecols=['date', 'ibgeID', 'newCases', 'totalCases',
                                  'newDeaths', 'deaths'])
        frames.append(df[df['ibgeID'] == IBGE_ID])
    df = pd.concat(frames).sort_values('date')
    if df.empty:
        raise RuntimeError(f"Município {IBGE_ID} não encontrado na fonte.")

    dates = pd.date_range(START, periods=N_DAYS, freq='D')
    df['date'] = pd.to_datetime(df['date'])
    df = df.set_index('date').reindex(dates)
    df[['totalCases', 'deaths']] = df[['totalCases', 'deaths']].ffill().fillna(0)
    df[['newCases', 'newDeaths']] = df[['newCases', 'newDeaths']].fillna(0)

    out = pd.DataFrame({
        'day': range(N_DAYS),
        'date': dates.strftime('%Y-%m-%d'),
        'daily_cases': df['newCases'].astype(int).values,
        'cumulative_cases': df['totalCases'].astype(int).values,
        'daily_deaths': df['newDeaths'].astype(int).values,
        'cumulative_deaths': df['deaths'].astype(int).values,
    })
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    out.to_csv(output_path, index=False)
    print(f"  Salvo: {output_path} ({len(out)} dias, "
          f"{out['cumulative_cases'].iloc[-1]:,} casos, "
          f"{out['cumulative_deaths'].iloc[-1]:,} óbitos)")
    return out


if __name__ == '__main__':
    try:
        download_and_prepare()
    except Exception as e:
        sys.exit(f"ERRO: não foi possível obter a série real ({e}).")
