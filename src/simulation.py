"""
simulation.py — Motor de Simulação com Covasim

Executa cenários individuais e Monte Carlo para as três políticas.
Aceita beta calibrado via calibration.py para ancorar simulações
em dados reais de São Leopoldo/RS.
"""

import covasim as cv
import numpy as np
from src.config import SEED, POP_SIZE, DURATION
from src.digital_twin import DigitalTwinPolicy

_DEFAULT_ZONES = None

def default_zone_assignment():
    """Distribuição urbana padrão (40% centro, 15% em cada periferia), fixa entre rodadas."""
    global _DEFAULT_ZONES
    if _DEFAULT_ZONES is None:
        rng = np.random.default_rng(SEED)
        probs = [0.40, 0.15, 0.15, 0.15, 0.15]
        _DEFAULT_ZONES = rng.choice(5, size=POP_SIZE, p=probs)
    return _DEFAULT_ZONES


def run_scenario(
    policy_name,
    label,
    seed=SEED,
    risk_threshold=None,
    capacity_limit=None,
    seasonality_factor=None,
    adherence_rate=None,
    response_delay_days=None,
    beta_calibrated=None,
    zone_assignment=None,       # ← distribuição urbana realista (UrbanGeography)
    reported_zone_assignment=None  # zonas reportadas com erro de GPS (análise de robustez)
):
    """
    Executa um cenário único de simulação com Covasim.

    Parâmetros:
    -----------
    policy_name : str
        'no_action', 'lockdown_global' ou 'risk_targeted'

    label : str
        Nome descritivo da política (para gráficos)

    seed : int
        Seed aleatória para reprodutibilidade

    risk_threshold : float, optional
        Limiar de risco para política 'risk_targeted'
        Padrão: DEFAULT_RISK_THRESHOLD (config.py)

    capacity_limit : float, optional
        Limiar de capacidade para política 'lockdown_global'
        Padrão: DEFAULT_CAPACITY_LIMIT (config.py)

    seasonality_factor : float, optional
        Fator de sazonalidade (1.0 = normal, <1.0 = inverno)
        Padrão: 1.0

    adherence_rate : float, optional
        Taxa de adesão às medidas (0.0 a 1.0)
        Padrão: 1.0

    response_delay_days : int, optional
        Atraso em dias antes de aplicar a política
        Padrão: 0

    beta_calibrated : float, optional
        Beta de transmissão calibrado com dados reais (Brasil.io).
        Se None, usa o padrão do Covasim (0.016).
        Obtido via EpidemiologicalCalibration.get_covasim_beta()

    Retorna:
    --------
    dict com métricas da simulação
    """

    from src.config import (
        DEFAULT_RISK_THRESHOLD,
        DEFAULT_CAPACITY_LIMIT
    )

    # Defaults opcionais
    if risk_threshold is None:
        risk_threshold = DEFAULT_RISK_THRESHOLD
    if capacity_limit is None:
        capacity_limit = DEFAULT_CAPACITY_LIMIT
    if seasonality_factor is None:
        seasonality_factor = 1.0
    if adherence_rate is None:
        adherence_rate = 1.0
    if response_delay_days is None:
        response_delay_days = 0
    if zone_assignment is None:
        zone_assignment = default_zone_assignment()

    # ===== PARÂMETROS DO COVASIM =====
    sim_params = dict(
        pop_size=POP_SIZE,
        pop_type='hybrid',
        n_days=DURATION,
        rand_seed=seed,
        verbose=0
    )

    # Usar beta calibrado se fornecido
    if beta_calibrated is not None:
        sim_params['beta'] = beta_calibrated

    sim = cv.Sim(**sim_params)

    # ===== POLÍTICA =====
    policy_config = DigitalTwinPolicy(
        policy_type=policy_name,
        risk_threshold=risk_threshold,
        capacity_limit=capacity_limit,
        seasonality_factor=seasonality_factor,
        adherence_rate=adherence_rate,
        response_delay_days=response_delay_days,
        zone_assignment=zone_assignment,    # ← passa distribuição urbana
        reported_zone_assignment=reported_zone_assignment
    )
    sim.update_pars(interventions=policy_config)

    sim.run()

    policy_run = sim.get_intervention(DigitalTwinPolicy)

    return {
        'days': sim.tvec,
        'active_cases': sim.results['n_infectious'],
        'cumulative_infections': sim.results['cum_infections'][-1],
        'pdr_total': policy_run.pdr_accumulated,
        'pdr_ts': policy_run.history['pdr'],
        'mobility_total': policy_run.mobility_accumulated,
        'mobility_ts': policy_run.history['mobility'],
        'data_edge': policy_run.data_sent_edge,
        'data_cloud': policy_run.data_sent_cloud,
        'zone_history': policy_run.history['zones_infectious'],
        'hospital_occupancy': policy_run.history['hospital_occupancy'],
        'days_in_hotspot_critical': policy_run.history['days_in_hotspot_critical'],
        'policy_reversals': (
            policy_run.history['policy_reversals'][-1]
            if policy_run.history['policy_reversals'] else 0
        ),
        'policy_reversals_ts': policy_run.history['policy_reversals'],
        'hospital_peak': float(np.max(policy_run.history['hospital_occupancy'])),
        'zone': np.asarray(zone_assignment),
        'quarantine_days_per_agent': policy_run.quarantine_days_per_agent,
        'ever_infected': ~np.isnan(sim.people.date_exposed),
        'dead': sim.people.dead.copy(),
        # Metadado: informa se simulação usou beta calibrado
        'beta_used': sim_params.get('beta', 0.016),
        'beta_calibrated': beta_calibrated is not None,
    }


def run_monte_carlo(
    policy_name,
    label,
    n_runs=10,
    risk_threshold=None,
    capacity_limit=None,
    beta_calibrated=None,
    zone_assignment=None        # ← propaga para run_scenario
):
    """
    Executa Monte Carlo para um cenário.

    Parâmetros:
    -----------
    policy_name : str
        'no_action', 'lockdown_global' ou 'risk_targeted'

    label : str
        Nome descritivo da política

    n_runs : int
        Número de rodadas Monte Carlo

    risk_threshold : float, optional
        Para sensitivity analysis

    capacity_limit : float, optional
        Para sensitivity analysis

    beta_calibrated : float, optional
        Beta calibrado com dados reais.
        Se None, usa padrão do Covasim.

    Retorna:
    --------
    dict com médias e desvios-padrão de todas as métricas
    """

    source = (
        f"beta calibrado={beta_calibrated:.6f}"
        if beta_calibrated is not None
        else "beta padrão Covasim"
    )
    print(f"--> Monte Carlo: '{label}' × {n_runs} rodadas [{source}]")

    all_cases        = []
    all_pdr_ts       = []
    all_mobility_ts  = []
    all_hospital_ts  = []
    all_hotspot_ts   = []
    all_reversals_ts = []
    total_inf        = []
    total_pdr        = []
    total_mobility   = []
    data_edge        = []
    data_cloud       = []
    hosp_peaks       = []
    days             = None
    last_zone_history = None

    for i in range(n_runs):
        current_seed = SEED + i
        res = run_scenario(
            policy_name, label,
            seed=current_seed,
            risk_threshold=risk_threshold,
            capacity_limit=capacity_limit,
            beta_calibrated=beta_calibrated,
            zone_assignment=zone_assignment    # ← mesma distribuição para todas as rodadas
        )

        all_cases.append(res['active_cases'])
        all_pdr_ts.append(res['pdr_ts'])
        all_mobility_ts.append(res['mobility_ts'])
        all_hospital_ts.append(res['hospital_occupancy'])
        all_hotspot_ts.append(res['days_in_hotspot_critical'])
        all_reversals_ts.append(res['policy_reversals_ts'])
        total_inf.append(res['cumulative_infections'])
        total_pdr.append(res['pdr_total'])
        total_mobility.append(res['mobility_total'])
        data_edge.append(res['data_edge'])
        data_cloud.append(res['data_cloud'])
        hosp_peaks.append(res['hospital_peak'])
        days = res['days']
        last_zone_history = res['zone_history']

    return {
        'label': label,
        'days': days,
        'mean_cases': np.mean(all_cases, axis=0),
        'std_cases': np.std(all_cases, axis=0),
        'mean_pdr_ts': np.mean(all_pdr_ts, axis=0),
        'mean_mobility_ts': np.mean(all_mobility_ts, axis=0),
        'mean_inf_total': np.mean(total_inf),
        'std_inf_total': np.std(total_inf),
        'std_pdr_total': np.std(total_pdr),
        'mean_hospital_peak': np.mean(hosp_peaks),
        'std_hospital_peak': np.std(hosp_peaks),
        'mean_pdr_total': np.mean(total_pdr),
        'mean_mobility_total': np.mean(total_mobility),
        'mean_data_edge': np.mean(data_edge),
        'mean_data_cloud': np.mean(data_cloud),
        'hospital_occupancy': np.mean(all_hospital_ts, axis=0).tolist(),
        'days_in_hotspot_critical': np.mean(all_hotspot_ts, axis=0).tolist(),
        'policy_reversals': np.mean(all_reversals_ts, axis=0).tolist(),
        'sample_zone_history': last_zone_history,
        # Metadado
        'beta_calibrated': beta_calibrated is not None,
        'beta_used': beta_calibrated if beta_calibrated is not None else 0.016,
    }