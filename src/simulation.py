import covasim as cv
import numpy as np
from src.config import SEED, POP_SIZE, DURATION
from src.digital_twin import DigitalTwinPolicy

def run_scenario(policy_name, label, seed=SEED):
    sim = cv.Sim(
        pop_size=POP_SIZE,
        pop_type='hybrid',
        n_days=DURATION,
        rand_seed=seed,
        verbose=0
    )
    
    policy_config = DigitalTwinPolicy(policy_type=policy_name)
    sim.update_pars(interventions=policy_config)
    
    sim.run()
    
    policy_run = sim.get_intervention(DigitalTwinPolicy)
    
    return {
        'days': sim.tvec,
        'active_cases': sim.results['n_infectious'],
        'cumulative_infections': sim.results['cum_infections'][-1],
        'pdr_total': policy_run.pdr_accumulated,
        'pdr_ts': policy_run.history['pdr'],
        'mobility_total': policy_run.mobility_accumulated,  # ← NOVO
        'mobility_ts': policy_run.history['mobility'],       # ← NOVO
        'data_edge': policy_run.data_sent_edge,
        'data_cloud': policy_run.data_sent_cloud,
        'zone_history': policy_run.history['zones_infectious']
    }

def run_monte_carlo(policy_name, label, n_runs=10): # Ajuste n_runs conforme necessário
    print(f"--> Rodando Monte Carlo para '{label}' ({n_runs} vezes)...")
    
    all_cases = []
    all_pdr_ts = []
    all_mobility_ts = []  # ← NOVO
    total_inf = []
    total_pdr = []
    total_mobility = []  # ← NOVO
    data_edge = []
    data_cloud = []
    days = None
    last_zone_history = None
    
    for i in range(n_runs):
        current_seed = SEED + i
        res = run_scenario(policy_name, label, seed=current_seed)
        
        all_cases.append(res['active_cases'])
        all_pdr_ts.append(res['pdr_ts'])
        all_mobility_ts.append(res['mobility_ts'])  # ← NOVO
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
        'sample_zone_history': last_zone_history,
    }