"""
robustness_covasim.py — Robustez a erro de GPS e equidade, sobre o Covasim

Substitui a versão anterior (robustness_analysis.RobustnessTest), que sorteava
scores de risco uniformes e infecções com um modelo de brinquedo, sem passar
pelo Covasim nem pela política. Aqui cada nível de ruído roda a política
Gêmeo Digital completa: a borda e a nuvem enxergam a zona REPORTADA (com erro),
enquanto a transmissão e as métricas usam a zona VERDADEIRA.

Gini é calculado sobre as taxas por zona (quarentena, infecção, óbito).
"""

import numpy as np
import pandas as pd

from src.config import POP_SIZE, SEED
from src.simulation import run_scenario, default_zone_assignment


def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    if x.sum() == 0:
        return 0.0
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def noisy_zones(zones, gps_std, rng, n_zones=5):
    """
    P(zona errada) cresce linearmente com o desvio do GPS: 200 m -> 30%.
    (A regra original, min(0.3, std/100), saturava já em 30 m, o que tornava
    idênticos os níveis 50–200 m.) Agente com erro é atribuído a uma zona vizinha.
    """
    p = min(0.3, gps_std / 200 * 0.3)
    out = zones.copy()
    err = rng.random(len(zones)) < p
    out[err] = (out[err] + rng.choice([-1, 1], err.sum())) % n_zones
    return out


def run_robustness(noise_levels=(0, 50, 100, 150, 200), n_runs=20,
                   policy='risk_targeted', beta=None):
    zones = np.asarray(default_zone_assignment())
    rows = []
    for std in noise_levels:
        print(f"   Ruído GPS {std} m ...")
        for i in range(n_runs):
            rng = np.random.default_rng(SEED + 1000 + i)
            rep = noisy_zones(zones, std, rng)
            res = run_scenario(policy, policy, seed=SEED + i, beta_calibrated=beta,
                               zone_assignment=zones, reported_zone_assignment=rep)
            q_rate, i_rate, d_rate = [], [], []
            for z in range(5):
                m = zones == z
                q_rate.append(res['quarantine_days_per_agent'][m].mean())
                i_rate.append(res['ever_infected'][m].mean())
                d_rate.append(res['dead'][m].mean())
            rows.append(dict(noise=std, run=i,
                             infections=res['cumulative_infections'],
                             pdr=res['pdr_total'],
                             gini_quarantine=gini(q_rate),
                             gini_infection=gini(i_rate),
                             gini_death=gini(d_rate),
                             misassigned=float((rep != zones).mean())))
    df = pd.DataFrame(rows)
    summary = df.groupby('noise').agg(['mean', 'std']).drop(columns='run')
    return df, summary
