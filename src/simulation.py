import covasim as cv
import numpy as np
from src.config import SEED, POP_SIZE, DURATION
from src.digital_twin import DigitalTwinPolicy

def run_scenario(policy_name, label, seed=SEED, risk_threshold=None, capacity_limit=None,
                 seasonality_factor=None, adherence_rate=None, response_delay_days=None):
    """
    Executa um scenario único de simulação.
    
    Parâmetros:
    -----------
    policy_name : str
        'no_action', 'lockdown_global' ou 'risk_targeted'
    
    label : str
        Descrição da política (para gráficos)
    
    seed : int
        Seed aleatória para reprodutibilidade
    
    risk_threshold : float, optional
        Threshold de risco para policy 'risk_targeted' (default: 0.7)
    
    capacity_limit : float, optional
        Threshold de capacidade para policy 'lockdown_global' (default: 0.01)
    
    seasonality_factor : float, optional
        Fator de sazonalidade (default: 1.0)
        < 1.0 = inverno (menos mobilidade)
        > 1.0 = verão (mais mobilidade)
    
    adherence_rate : float, optional
        Taxa de adesão às medidas (default: 1.0)
        0.7 = 70% das pessoas aderem
    
    response_delay_days : int, optional
        Atraso em dias para aplicar política (default: 0)
    """
    sim = cv.Sim(
        pop_size=POP_SIZE,
        pop_type='hybrid',
        n_days=DURATION,
        rand_seed=seed,
        verbose=0
    )
    
    # Usa defaults se não fornecidos
    if risk_threshold is None:
        from src.config import DEFAULT_RISK_THRESHOLD
        risk_threshold = DEFAULT_RISK_THRESHOLD
    if capacity_limit is None:
        from src.config import DEFAULT_CAPACITY_LIMIT
        capacity_limit = DEFAULT_CAPACITY_LIMIT
    if seasonality_factor is None:
        seasonality_factor = 1.0
    if adherence_rate is None:
        adherence_rate = 1.0
    if response_delay_days is None:
        response_delay_days = 0
    
    policy_config = DigitalTwinPolicy(
        policy_type=policy_name,
        risk_threshold=risk_threshold,
        capacity_limit=capacity_limit,
        seasonality_factor=seasonality_factor,
        adherence_rate=adherence_rate,
        response_delay_days=response_delay_days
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
        # ← NOVO (Nível 2): Métricas hospitalares
        'hospital_occupancy': policy_run.history['hospital_occupancy'],
        'days_in_hotspot_critical': policy_run.history['days_in_hotspot_critical'],
        'policy_reversals': policy_run.history['policy_reversals'][-1] if policy_run.history['policy_reversals'] else 0,
        'policy_reversals_ts': policy_run.history['policy_reversals'],
    }

def run_monte_carlo(policy_name, label, n_runs=10, risk_threshold=None, capacity_limit=None):
    """
    Executa Monte Carlo para um cenário.
    
    Parâmetros:
    -----------
    policy_name : str
        'no_action', 'lockdown_global' ou 'risk_targeted'
    
    label : str
        Descrição da política
    
    n_runs : int
        Número de rodadas Monte Carlo
    
    risk_threshold : float, optional
        Threshold de risco (para sensitivity analysis)
    
    capacity_limit : float, optional
        Threshold de capacidade (para sensitivity analysis)
    """
    print(f"--> Rodando Monte Carlo para '{label}' ({n_runs} vezes)...")
    
    all_cases = []
    all_pdr_ts = []
    all_mobility_ts = []  # ← NOVO
    all_hospital_ts = []
    all_hotspot_ts = []
    all_reversals_ts = []
    total_inf = []
    total_pdr = []
    total_mobility = []  # ← NOVO
    data_edge = []
    data_cloud = []
    days = None
    last_zone_history = None
    
    for i in range(n_runs):
        current_seed = SEED + i
        res = run_scenario(policy_name, label, seed=current_seed,
                          risk_threshold=risk_threshold,
                          capacity_limit=capacity_limit)
        
        all_cases.append(res['active_cases'])
        all_pdr_ts.append(res['pdr_ts'])
        all_mobility_ts.append(res['mobility_ts'])  # ← NOVO
        all_hospital_ts.append(res['hospital_occupancy'])
        all_hotspot_ts.append(res['days_in_hotspot_critical'])
        all_reversals_ts.append(res['policy_reversals_ts'])
        total_inf.append(res['cumulative_infections'])
        total_pdr.append(res['pdr_total'])
        total_mobility.append(res['mobility_total'])  # ← NOVO
        data_edge.append(res['data_edge'])
        data_cloud.append(res['data_cloud'])
        days = res['days']
        last_zone_history = res['zone_history']
    
    return {
        'label': label,
        'days': days,
        'mean_cases': np.mean(all_cases, axis=0),
        'std_cases': np.std(all_cases, axis=0),
        'mean_pdr_ts': np.mean(all_pdr_ts, axis=0),
        'mean_mobility_ts': np.mean(all_mobility_ts, axis=0),  # ← NOVO
        'mean_inf_total': np.mean(total_inf),
        'mean_pdr_total': np.mean(total_pdr),
        'mean_mobility_total': np.mean(total_mobility),  # ← NOVO
        'mean_data_edge': np.mean(data_edge),
        'mean_data_cloud': np.mean(data_cloud),
        'hospital_occupancy': np.mean(all_hospital_ts, axis=0).tolist(),
        'days_in_hotspot_critical': np.mean(all_hotspot_ts, axis=0).tolist(),
        'policy_reversals': np.mean(all_reversals_ts, axis=0).tolist(),
        'sample_zone_history': last_zone_history,
    }
