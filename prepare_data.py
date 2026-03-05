"""
prepare_data.py — Preparação do Dataset Real

Baixa e processa dados de COVID-19 de São Leopoldo-RS
a partir do Brasil.io para uso na calibração epidemiológica.

Uso:
    python prepare_data.py

Saída:
    data/sao_leopoldo_covid.csv
"""

import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt


# ===== CONFIGURAÇÕES =====
CITY = 'São Leopoldo'
STATE = 'RS'
POP_SIZE_SL = 229000          # População estimada de São Leopoldo (IBGE)
UNDERREPORTING_FACTOR = 7     # Fator de subnotificação (literatura: 5-10x)
OUTPUT_DIR = 'data'
OUTPUT_FILE = 'data/sao_leopoldo_covid.csv'

BRASIL_IO_URL = (
    'https://data.brasil.io/dataset/covid19/caso_full.csv.gz'
)


def download_and_prepare(
    city=CITY,
    state=STATE,
    underreporting_factor=UNDERREPORTING_FACTOR,
    output_path=OUTPUT_FILE,
    plot=True
):
    """
    Baixa dados do Brasil.io, filtra cidade e prepara CSV para calibração.

    Parâmetros:
    -----------
    city : str
        Nome do município (ex: 'São Leopoldo')

    state : str
        Sigla do estado (ex: 'RS')

    underreporting_factor : float
        Fator de correção de subnotificação.
        Literatura estima 5-10x para COVID-19 no Brasil.
        Padrão: 7 (conservador).

    output_path : str
        Caminho de saída do CSV processado.

    plot : bool
        Se True, salva gráfico da série histórica.

    Retorna:
    --------
    pd.DataFrame : série processada
    """

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"PREPARAÇÃO DE DADOS — {city}/{state}")
    print(f"{'='*60}")

    # ===== 1. DOWNLOAD =====
    print(f"\n[1/4] Baixando dados do Brasil.io...")
    print(f"      URL: {BRASIL_IO_URL}")

    try:
        df_raw = pd.read_csv(
            BRASIL_IO_URL,
            compression='gzip',
            usecols=[
                'date', 'city', 'state',
                'new_confirmed', 'last_available_confirmed',
                'new_deaths', 'last_available_deaths'
            ],
            dtype={
                'city': str,
                'state': str,
                'new_confirmed': 'Int64',
                'last_available_confirmed': 'Int64',
                'new_deaths': 'Int64',
                'last_available_deaths': 'Int64',
            }
        )
        print(f"      Download OK — {len(df_raw):,} linhas totais")

    except Exception as e:
        print(f"\n      ERRO no download: {e}")
        print(f"      Usando dados sintéticos para desenvolvimento.")
        return _generate_synthetic_fallback(output_path)

    # ===== 2. FILTRAR CIDADE =====
    print(f"\n[2/4] Filtrando {city}/{state}...")

    df_city = df_raw[
        (df_raw['city'] == city) &
        (df_raw['state'] == state)
    ].copy()

    if len(df_city) == 0:
        print(f"      AVISO: Cidade não encontrada. Usando dados sintéticos.")
        return _generate_synthetic_fallback(output_path)

    df_city = df_city.sort_values('date').reset_index(drop=True)

    # Converter para int, tratar NaN
    for col in ['new_confirmed', 'last_available_confirmed',
                'new_deaths', 'last_available_deaths']:
        df_city[col] = df_city[col].fillna(0).astype(int)

    # Corrigir valores negativos (erros de notificação retroativa)
    df_city['new_confirmed'] = df_city['new_confirmed'].clip(lower=0)
    df_city['new_deaths'] = df_city['new_deaths'].clip(lower=0)

    print(f"      {len(df_city)} dias encontrados")
    print(f"      Período: {df_city['date'].iloc[0]} → {df_city['date'].iloc[-1]}")
    print(f"      Pico diário (notificado): {df_city['new_confirmed'].max()} casos")
    print(f"      Total acumulado (notificado): {df_city['last_available_confirmed'].iloc[-1]:,}")

    # ===== 3. APLICAR CORREÇÃO DE SUBNOTIFICAÇÃO =====
    print(f"\n[3/4] Aplicando fator de subnotificação ({underreporting_factor}x)...")

    df_city['daily_cases'] = (
        df_city['new_confirmed'] * underreporting_factor
    ).astype(int)

    df_city['cumulative_cases'] = (
        df_city['last_available_confirmed'] * underreporting_factor
    ).astype(int)

    df_city['daily_deaths'] = df_city['new_deaths']
    df_city['cumulative_deaths'] = df_city['last_available_deaths']

    # Suavização por média móvel 7 dias (reduz ruído de fim de semana)
    df_city['daily_cases_smooth'] = (
        df_city['daily_cases']
        .rolling(window=7, min_periods=1, center=True)
        .mean()
        .round()
        .astype(int)
    )

    # ===== 4. FORMATAR PARA calibration.py =====
    print(f"\n[4/4] Formatando CSV para calibração...")

    df_out = pd.DataFrame({
        'day': range(len(df_city)),
        'date': df_city['date'].values,
        'daily_cases': df_city['daily_cases_smooth'].values,
        'cumulative_cases': df_city['cumulative_cases'].values,
        'daily_deaths': df_city['daily_deaths'].values,
        'cumulative_deaths': df_city['cumulative_deaths'].values,
        'daily_cases_raw': df_city['daily_cases'].values,
    })

    df_out.to_csv(output_path, index=False)

    print(f"\n{'='*60}")
    print(f"DATASET SALVO: {output_path}")
    print(f"{'='*60}")
    print(f"  Dias totais:          {len(df_out)}")
    print(f"  Pico diário (corrig): {df_out['daily_cases'].max():,} casos/dia")
    print(f"  Total acumulado:      {df_out['cumulative_cases'].iloc[-1]:,} casos")
    print(f"  Fator subnotif.:      {underreporting_factor}x")
    print(f"  Suavização:           Média móvel 7 dias")

    # ===== GRÁFICO OPCIONAL =====
    if plot:
        _plot_series(df_out, city, state, underreporting_factor)

    return df_out


def _plot_series(df, city, state, factor):
    """Salva gráfico da série histórica para documentação."""

    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    fig.suptitle(
        f'Série Histórica COVID-19 — {city}/{state}\n'
        f'(Fator de subnotificação: {factor}x)',
        fontsize=13, fontweight='bold'
    )

    # Plot 1: Casos diários
    ax = axes[0]
    ax.bar(df['day'], df['daily_cases_raw'],
           color='lightcoral', alpha=0.5, label='Bruto')
    ax.plot(df['day'], df['daily_cases'],
            color='red', linewidth=2, label='Suavizado (MM7)')
    ax.set_ylabel('Novos Casos/Dia (corrigido)', fontweight='bold')
    ax.set_title('Casos Diários', fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # Plot 2: Casos acumulados
    ax = axes[1]
    ax.plot(df['day'], df['cumulative_cases'],
            color='darkred', linewidth=2.5)
    ax.fill_between(df['day'], df['cumulative_cases'],
                    alpha=0.2, color='red')
    ax.set_xlabel('Dia (desde 1º caso)', fontweight='bold')
    ax.set_ylabel('Casos Acumulados (corrigido)', fontweight='bold')
    ax.set_title('Casos Acumulados', fontweight='bold')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    os.makedirs('output', exist_ok=True)
    plt.savefig('output/00_serie_historica_real.png', dpi=300, bbox_inches='tight')
    print(f"\n  Gráfico salvo: output/00_serie_historica_real.png")
    plt.close()


def _generate_synthetic_fallback(output_path):
    """
    Fallback: gera série sintética caso download falhe.
    Usada apenas para desenvolvimento sem conexão.
    """

    print("\n  ATENÇÃO: Usando dados SINTÉTICOS (fallback)")
    print("  Para dados reais, verifique sua conexão com a internet.")

    n_days = 365
    peak_day = 100
    pop_size = POP_SIZE_SL

    days = np.arange(n_days)

    # Curva gaussiana (aproximação de pico epidêmico)
    daily_raw = (pop_size * 0.003) * np.exp(
        -(days - peak_day)**2 / (2 * 40**2)
    )
    daily_raw += np.random.normal(0, daily_raw.max() * 0.05, n_days)
    daily_raw = np.maximum(daily_raw, 0).astype(int)

    cumulative = np.cumsum(daily_raw)

    df_out = pd.DataFrame({
        'day': days,
        'date': [f'2020-{(d//30)+3:02d}-{(d%30)+1:02d}' for d in days],
        'daily_cases': daily_raw,
        'cumulative_cases': cumulative,
        'daily_deaths': (daily_raw * 0.01).astype(int),
        'cumulative_deaths': (cumulative * 0.01).astype(int),
        'daily_cases_raw': daily_raw,
    })

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df_out.to_csv(output_path, index=False)

    print(f"  Dados sintéticos salvos: {output_path}")
    print(f"  Pico diário: {daily_raw.max():,} casos/dia")
    print(f"  Total: {cumulative[-1]:,} casos acumulados")

    return df_out


if __name__ == '__main__':
    df = download_and_prepare()
    print(f"\nPrimeiros 5 dias:\n{df.head()}")
    print(f"\nÚltimos 5 dias:\n{df.tail()}")