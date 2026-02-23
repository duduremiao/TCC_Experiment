"""
Cenários Contrafactuais — Nível 2

Testa robustez das políticas contra:
1. Sazonalidade (inverno = +20% transmissão, -20% mobilidade)
2. Adesão variável (70-80% das pessoas aderem a medidas)
3. Atrasos de resposta (1-7 dias para identificar hotspot)
4. Choques de comportamento (queda abrupta de adesão)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.simulation import run_scenario


class ContrafactualScenario:
    """
    Define um cenário contrafactual específico.
    
    Parâmetros:
    -----------
    name : str
        Nome descritivo do cenário
    
    seasonality_factor : float
        1.0 = normal
        0.8 = inverno (-20% mobilidade)
        1.2 = verão (+20% mobilidade)
    
    adherence_rate : float
        1.0 = 100% adesão
        0.7 = 70% das pessoas aderem
    
    response_delay_days : int
        Atraso em dias antes de aplicar política
    """
    
    def __init__(self, name, seasonality_factor=1.0, adherence_rate=1.0, response_delay_days=0):
        self.name = name
        self.seasonality_factor = seasonality_factor
        self.adherence_rate = adherence_rate
        self.response_delay_days = response_delay_days
    
    def __str__(self):
        return (f"Cenário: {self.name}\n"
               f"  Sazonalidade: {self.seasonality_factor:.1f}x\n"
               f"  Adesão: {self.adherence_rate*100:.0f}%\n"
               f"  Atraso resposta: {self.response_delay_days} dias")


# ===== DEFINIÇÃO DE CENÁRIOS PADRÃO =====

CONTRAFACTUAL_SCENARIOS = {
    
    'baseline': ContrafactualScenario(
        name='Baseline (Ideal)',
        seasonality_factor=1.0,
        adherence_rate=1.0,
        response_delay_days=0
    ),
    
    'winter': ContrafactualScenario(
        name='Inverno (+Transmissão)',
        seasonality_factor=0.8,  # Mais pessoas em casa = menos mobilidade
        adherence_rate=1.0,
        response_delay_days=0
    ),
    
    'low_adherence': ContrafactualScenario(
        name='Adesão Baixa (70%)',
        seasonality_factor=1.0,
        adherence_rate=0.7,
        response_delay_days=0
    ),
    
    'delayed_response_3days': ContrafactualScenario(
        name='Resposta Atrasada (3 dias)',
        seasonality_factor=1.0,
        adherence_rate=1.0,
        response_delay_days=3
    ),
    
    'delayed_response_7days': ContrafactualScenario(
        name='Resposta Atrasada (7 dias)',
        seasonality_factor=1.0,
        adherence_rate=1.0,
        response_delay_days=7
    ),
    
    'worst_case': ContrafactualScenario(
        name='Pior Caso (Inverno + Baixa Adesão + 7d delay)',
        seasonality_factor=0.8,
        adherence_rate=0.7,
        response_delay_days=7
    ),
}


def run_contrafactual_scenario(policy_name, label, scenario_key, n_runs=5):
    """
    Executa simulação com cenário contrafactual específico.
    
    Parâmetros:
    -----------
    policy_name : str
        'no_action', 'lockdown_global' ou 'risk_targeted'
    
    label : str
        Nome da política
    
    scenario_key : str
        Chave do cenário em CONTRAFACTUAL_SCENARIOS
    
    n_runs : int
        Rodadas Monte Carlo
    
    Retorna:
    --------
    dict : resultados agregados (mean/std)
    """
    
    if scenario_key not in CONTRAFACTUAL_SCENARIOS:
        raise ValueError(f"Cenário '{scenario_key}' não existe")
    
    scenario = CONTRAFACTUAL_SCENARIOS[scenario_key]
    print(f"\n   {scenario.name}")
    
    inf_list = []
    pdr_list = []
    mob_list = []
    hospital_list = []
    hotspot_list = []
    reversals_list = []
    
    for run_idx in range(n_runs):
        seed = 42 + run_idx
        
        res = run_scenario(
            policy_name, label, seed=seed,
            seasonality_factor=scenario.seasonality_factor,
            adherence_rate=scenario.adherence_rate,
            response_delay_days=scenario.response_delay_days
        )
        
        inf_list.append(res['cumulative_infections'])
        pdr_list.append(res['pdr_total'])
        mob_list.append(res['mobility_total'])
        hospital_list.append(np.mean(res.get('hospital_occupancy', [0])))
        hotspot_list.append(np.sum(res.get('days_in_hotspot_critical', [0])))
        reversals_list.append(res.get('policy_reversals', 0))
    
    return {
        'scenario_name': scenario.name,
        'policy': label,
        'mean_infections': np.mean(inf_list),
        'std_infections': np.std(inf_list),
        'mean_pdr': np.mean(pdr_list),
        'std_pdr': np.std(pdr_list),
        'mean_mobility': np.mean(mob_list),
        'std_mobility': np.std(mob_list),
        'mean_hospital_occupancy': np.mean(hospital_list),
        'mean_days_critical_hotspot': np.mean(hotspot_list),
        'mean_policy_reversals': np.mean(reversals_list),
    }


def run_all_contrafactual_scenarios(policy_scenarios, n_runs=5):
    """
    Executa todos os cenários contrafactuais para múltiplas políticas.
    
    Parâmetros:
    -----------
    policy_scenarios : dict
        {
            'no_action': 'Sem Controle',
            'lockdown_global': 'Lockdown Reativo',
            'risk_targeted': 'Gêmeo Digital'
        }
    
    n_runs : int
        Rodadas por cenário
    
    Retorna:
    --------
    dict : {scenario_key: DataFrame com resultados de todas as políticas}
    """
    
    results_by_scenario = {}
    
    for scenario_key in CONTRAFACTUAL_SCENARIOS.keys():
        print(f"\n🔄 Cenário: {scenario_key}")
        
        scenario_results = []
        
        for policy_name, policy_label in policy_scenarios.items():
            try:
                result = run_contrafactual_scenario(
                    policy_name, policy_label, scenario_key, n_runs=n_runs
                )
                scenario_results.append(result)
            except Exception as e:
                print(f"   ❌ Erro em {policy_label}: {e}")
        
        results_by_scenario[scenario_key] = pd.DataFrame(scenario_results)
    
    return results_by_scenario


def plot_contrafactual_comparison(results_by_scenario, output_dir='output'):
    """
    Plota comparação de cenários contrafactuais.
    
    Mostra como cada política responde a adversidades.
    
    Parâmetros:
    -----------
    results_by_scenario : dict
        Retorno de run_all_contrafactual_scenarios()
    
    output_dir : str
        Diretório de saída
    """
    
    import os
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Criar visualizações
    scenario_keys = list(results_by_scenario.keys())
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Robustez das Políticas — Cenários Contrafactuais', 
                 fontsize=14, fontweight='bold')
    
    # Eixo 1: Infecções por Cenário
    ax = axes[0, 0]
    for scenario_key in scenario_keys:
        df = results_by_scenario[scenario_key]
        policies = df['policy'].values
        infections = df['mean_infections'].values
        x = np.arange(len(scenario_keys))
        
    # Melhor approach: lado a lado
    x_pos = np.arange(len(scenario_keys))
    width = 0.25
    
    for idx, scenario_key in enumerate(scenario_keys):
        df = results_by_scenario[scenario_key]
        
        # Extrair dados
        if 'Sem Controle' in df['policy'].values:
            baseline = df[df['policy'] == 'Sem Controle']['mean_infections'].values[0]
        else:
            baseline = df['mean_infections'].values[0]
    
    # Plot 1: Infecções
    ax = axes[0, 0]
    policies = results_by_scenario[scenario_keys[0]]['policy'].values
    for policy_idx, policy in enumerate(policies):
        infections_by_scenario = []
        for scenario_key in scenario_keys:
            df = results_by_scenario[scenario_key]
            inf = df[df['policy'] == policy]['mean_infections'].values[0]
            infections_by_scenario.append(inf)
        
        ax.plot(scenario_keys, infections_by_scenario, 'o-', label=policy, linewidth=2, markersize=8)
    
    ax.set_xlabel('Cenário', fontweight='bold')
    ax.set_ylabel('Infecções Totais', fontweight='bold')
    ax.set_title('1. Robustez: Infecções por Cenário', fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # Plot 2: PDR
    ax = axes[0, 1]
    for policy in policies:
        pdr_by_scenario = []
        for scenario_key in scenario_keys:
            df = results_by_scenario[scenario_key]
            pdr = df[df['policy'] == policy]['mean_pdr'].values[0]
            pdr_by_scenario.append(pdr)
        
        ax.plot(scenario_keys, pdr_by_scenario, 's-', label=policy, linewidth=2, markersize=8)
    
    ax.set_xlabel('Cenário', fontweight='bold')
    ax.set_ylabel('PDR (Person-Days)', fontweight='bold')
    ax.set_title('2. Robustez: Custo Social', fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # Plot 3: Mobilidade
    ax = axes[0, 2]
    for policy in policies:
        mob_by_scenario = []
        for scenario_key in scenario_keys:
            df = results_by_scenario[scenario_key]
            mob = df[df['policy'] == policy]['mean_mobility'].values[0]
            mob_by_scenario.append(mob)
        
        ax.plot(scenario_keys, mob_by_scenario, '^-', label=policy, linewidth=2, markersize=8)
    
    ax.set_xlabel('Cenário', fontweight='bold')
    ax.set_ylabel('Mobilidade', fontweight='bold')
    ax.set_title('3. Robustez: Qualidade de Vida', fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # Plot 4: Hospital Occupancy
    ax = axes[1, 0]
    for policy in policies:
        hosp_by_scenario = []
        for scenario_key in scenario_keys:
            df = results_by_scenario[scenario_key]
            hosp = df[df['policy'] == policy]['mean_hospital_occupancy'].values[0]
            hosp_by_scenario.append(hosp)
        
        ax.plot(scenario_keys, hosp_by_scenario, 'o-', label=policy, linewidth=2, markersize=8)
    
    ax.axhline(y=1.0, color='red', linestyle='--', linewidth=2, label='Capacidade Máxima')
    ax.set_xlabel('Cenário', fontweight='bold')
    ax.set_ylabel('Ocupação Hospitalar (% x 100)', fontweight='bold')
    ax.set_title('4. Carga Hospitalar', fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # Plot 5: Days in Critical Hotspot
    ax = axes[1, 1]
    for policy in policies:
        hotspot_by_scenario = []
        for scenario_key in scenario_keys:
            df = results_by_scenario[scenario_key]
            hotspot = df[df['policy'] == policy]['mean_days_critical_hotspot'].values[0]
            hotspot_by_scenario.append(hotspot)
        
        ax.plot(scenario_keys, hotspot_by_scenario, 's-', label=policy, linewidth=2, markersize=8)
    
    ax.set_xlabel('Cenário', fontweight='bold')
    ax.set_ylabel('Dias em Hotspot Crítico', fontweight='bold')
    ax.set_title('5. Dinâmica Espacial', fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # Plot 6: Policy Reversals
    ax = axes[1, 2]
    for policy in policies:
        reversals_by_scenario = []
        for scenario_key in scenario_keys:
            df = results_by_scenario[scenario_key]
            rev = df[df['policy'] == policy]['mean_policy_reversals'].values[0]
            reversals_by_scenario.append(rev)
        
        ax.plot(scenario_keys, reversals_by_scenario, '^-', label=policy, linewidth=2, markersize=8)
    
    ax.set_xlabel('Cenário', fontweight='bold')
    ax.set_ylabel('Nº de Reversões (ON/OFF)', fontweight='bold')
    ax.set_title('6. Estabilidade de Política', fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/04_contrafactual_robustness.png', dpi=300, bbox_inches='tight')
    print(f"\n✅ Gráfico de contrafactuais salvo: {output_dir}/04_contrafactual_robustness.png")
    plt.close()


def print_contrafactual_summary(results_by_scenario):
    """
    Imprime sumário de robustez dos cenários contrafactuais.
    """
    
    print("\n" + "="*120)
    print("🔬 ANÁLISE DE ROBUSTEZ — CENÁRIOS CONTRAFACTUAIS")
    print("="*120)
    
    for scenario_key, df in results_by_scenario.items():
        scenario = CONTRAFACTUAL_SCENARIOS[scenario_key]
        print(f"\n├─ {scenario.name}")
        print(f"│")
        
        for _, row in df.iterrows():
            print(f"│  {row['policy']:30s} | " +
                  f"Inf: {int(row['mean_infections']):6,} | " +
                  f"PDR: {int(row['mean_pdr']):8,} | " +
                  f"Mob: {int(row['mean_mobility']):6,} | " +
                  f"Hosp: {row['mean_hospital_occupancy']:.2f}x | " +
                  f"Rev: {int(row['mean_policy_reversals']):2}")
        
        print(f"│")
    
    print("\n" + "="*120 + "\n")


if __name__ == '__main__':
    print("\n🧪 TESTE: Contrafactual Scenarios Module\n")
    print("Cenários disponíveis:")
    for key, scenario in CONTRAFACTUAL_SCENARIOS.items():
        print(f"  • {key}: {scenario.name}")
