"""
Análise de Sensibilidade — Nível 1

Varia risk_threshold e capacity_limit em grade pequena.
Reporta impacto em: infecções, PDR, mobilidade.

Saída: output/sensitivity_results.csv
"""

import numpy as np
import pandas as pd
from src.config import (
    RISK_THRESHOLDS_GRID,
    CAPACITY_LIMITS_GRID,
    DEFAULT_RISK_THRESHOLD,
    DEFAULT_CAPACITY_LIMIT,
    SEED
)
from src.simulation import run_scenario


def run_sensitivity_analysis(policy_type, label, n_runs=5, beta_calibrated=None):
    """
    Executa análise de sensibilidade para uma política.
    
    Parâmetros:
    -----------
    policy_type : str
        'lockdown_global' → varia capacity_limit
        'risk_targeted' → varia risk_threshold
    
    label : str
        Nome descritivo da política
    
    n_runs : int
        Número de rodadas Monte Carlo por configuração
    
    Retorna:
    --------
    DataFrame com colunas:
        parameter_name, parameter_value, 
        mean_infections, mean_pdr, mean_mobility,
        std_infections, std_pdr, std_mobility
    """
    
    results = []
    
    if policy_type == 'lockdown_global':
        # Varia capacity_limit
        parameters = CAPACITY_LIMITS_GRID
        param_name = 'capacity_limit'
    
    elif policy_type == 'risk_targeted':
        # Varia risk_threshold
        parameters = RISK_THRESHOLDS_GRID
        param_name = 'risk_threshold'
    
    else:
        print(f"❌ Policy '{policy_type}' não suportada em sensibilidade")
        return None
    
    total_params = len(parameters)
    
    for idx, param_value in enumerate(parameters):
        print(f"\n[{idx+1}/{total_params}] Testando {label} com {param_name}={param_value}")
        
        totals_inf = []
        totals_pdr = []
        totals_mobility = []
        
        for run_idx in range(n_runs):
            seed = SEED + run_idx
            
            # Cria scenario com parâmetro específico
            if policy_type == 'lockdown_global':
                res = run_scenario(
                    policy_type,
                    label,
                    seed=seed,
                    capacity_limit=param_value,
                    beta_calibrated=beta_calibrated
                )
            else:  # risk_targeted
                res = run_scenario(
                    policy_type,
                    label,
                    seed=seed,
                    risk_threshold=param_value,
                    beta_calibrated=beta_calibrated
                )
            
            totals_inf.append(res['cumulative_infections'])
            totals_pdr.append(res['pdr_total'])
            totals_mobility.append(res['mobility_total'])
        
        # Calcula estatísticas
        results.append({
            'policy': label,
            'parameter': param_name,
            'parameter_value': param_value,
            'mean_infections': np.mean(totals_inf),
            'std_infections': np.std(totals_inf),
            'mean_pdr': np.mean(totals_pdr),
            'std_pdr': np.std(totals_pdr),
            'mean_mobility': np.mean(totals_mobility),
            'std_mobility': np.std(totals_mobility),
        })
    
    return pd.DataFrame(results)


def plot_sensitivity_results(df_lockdown, df_risk, output_dir='output'):
    """
    Plota resultados de sensibilidade em gráficos 2x3.
    
    Parâmetros:
    -----------
    df_lockdown : DataFrame
        Resultados de sensibilidade para lockdown_global
    
    df_risk : DataFrame
        Resultados de sensibilidade para risk_targeted
    
    output_dir : str
        Diretório para salvar gráficos
    """
    
    import matplotlib.pyplot as plt
    import os
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle('Análise de Sensibilidade — Impacto de Parâmetros', fontsize=14, fontweight='bold')
    
    # Linha 1: Lockdown Global (capacity_limit)
    
    # Plot 1: Infecções vs capacity_limit
    ax = axes[0, 0]
    ax.errorbar(df_lockdown['parameter_value'], df_lockdown['mean_infections'],
                yerr=df_lockdown['std_infections'], fmt='o-', color='red', 
                capsize=5, linewidth=2, markersize=8, label='Lockdown')
    ax.set_xlabel('capacity_limit', fontweight='bold')
    ax.set_ylabel('Infecções Totais', fontweight='bold')
    ax.set_title('1. Infecções vs Threshold de Lockdown', fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Plot 2: PDR vs capacity_limit
    ax = axes[0, 1]
    ax.errorbar(df_lockdown['parameter_value'], df_lockdown['mean_pdr'],
                yerr=df_lockdown['std_pdr'], fmt='s-', color='orange',
                capsize=5, linewidth=2, markersize=8)
    ax.set_xlabel('capacity_limit', fontweight='bold')
    ax.set_ylabel('PDR (Person-Days)', fontweight='bold')
    ax.set_title('2. Custo Social vs Threshold', fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Mobilidade vs capacity_limit
    ax = axes[0, 2]
    ax.errorbar(df_lockdown['parameter_value'], df_lockdown['mean_mobility'],
                yerr=df_lockdown['std_mobility'], fmt='^-', color='purple',
                capsize=5, linewidth=2, markersize=8)
    ax.set_xlabel('capacity_limit', fontweight='bold')
    ax.set_ylabel('Mobilidade Acumulada', fontweight='bold')
    ax.set_title('3. Qualidade de Vida vs Threshold', fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Linha 2: Risk Targeted (risk_threshold)
    
    # Plot 4: Infecções vs risk_threshold
    ax = axes[1, 0]
    ax.errorbar(df_risk['parameter_value'], df_risk['mean_infections'],
                yerr=df_risk['std_infections'], fmt='o-', color='green',
                capsize=5, linewidth=2, markersize=8, label='Gêmeo Digital')
    ax.set_xlabel('risk_threshold', fontweight='bold')
    ax.set_ylabel('Infecções Totais', fontweight='bold')
    ax.set_title('4. Infecções vs Threshold de Risco', fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Plot 5: PDR vs risk_threshold
    ax = axes[1, 1]
    ax.errorbar(df_risk['parameter_value'], df_risk['mean_pdr'],
                yerr=df_risk['std_pdr'], fmt='s-', color='darkgreen',
                capsize=5, linewidth=2, markersize=8)
    ax.set_xlabel('risk_threshold', fontweight='bold')
    ax.set_ylabel('PDR (Person-Days)', fontweight='bold')
    ax.set_title('5. Custo Social vs Risk Threshold', fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Plot 6: Mobilidade vs risk_threshold
    ax = axes[1, 2]
    ax.errorbar(df_risk['parameter_value'], df_risk['mean_mobility'],
                yerr=df_risk['std_mobility'], fmt='^-', color='teal',
                capsize=5, linewidth=2, markersize=8)
    ax.set_xlabel('risk_threshold', fontweight='bold')
    ax.set_ylabel('Mobilidade Acumulada', fontweight='bold')
    ax.set_title('6. Qualidade de Vida vs Risk Threshold', fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/01_sensitivity_analysis.png', dpi=300, bbox_inches='tight')
    print(f"\n✅ Gráfico de sensibilidade salvo: {output_dir}/01_sensitivity_analysis.png")
    plt.close()


def print_sensitivity_summary(df_lockdown, df_risk):
    """
    Imprime tabelas resumidas de sensibilidade.
    """
    print("\n" + "="*100)
    print("📊 RESUMO DA ANÁLISE DE SENSIBILIDADE")
    print("="*100)
    
    print("\n🔴 LOCKDOWN GLOBAL — Variando capacity_limit:")
    print(df_lockdown[['parameter_value', 'mean_infections', 'mean_pdr', 'mean_mobility']].to_string(index=False))
    
    print("\n🟢 GÊMEO DIGITAL — Variando risk_threshold:")
    print(df_risk[['parameter_value', 'mean_infections', 'mean_pdr', 'mean_mobility']].to_string(index=False))
    
    print("\n🎯 INSIGHTS:")
    
    # Encontra configuração ótima em risk_targeted
    # Critério: minimizar infecções E PDR simultaneamente (score composto — menor = melhor)
    if len(df_risk) > 0:
        df_risk['score'] = (
            (df_risk['mean_infections'] / df_risk['mean_infections'].max()) * 0.5 +
            (df_risk['mean_pdr'] / df_risk['mean_pdr'].max()) * 0.5
        )
        best_risk_idx = df_risk['score'].idxmin()
        best_risk_config = df_risk.loc[best_risk_idx]

        print(f"   Configuração ÓTIMA (Gêmeo Digital): risk_threshold = {best_risk_config['parameter_value']}")
        print(f"   → Infecções: {int(best_risk_config['mean_infections']):,}")
        print(f"   → PDR (dias restrição): {int(best_risk_config['mean_pdr']):,}")
        print(f"   (critério: menor score composto — minimiza infecções + PDR)")
    
    print("\n" + "="*100 + "\n")


if __name__ == '__main__':
    # Executar análise completa (requer algumas rodadas)
    print("🔄 Iniciando análise de sensibilidade completa...\n")
    
    df_lockdown = run_sensitivity_analysis('lockdown_global', 'Lockdown Reativo', n_runs=5)
    df_risk = run_sensitivity_analysis('risk_targeted', 'Gêmeo Digital', n_runs=5)
    
    # Salvar em CSV
    df_lockdown.to_csv('output/sensitivity_lockdown.csv', index=False)
    df_risk.to_csv('output/sensitivity_risk_targeted.csv', index=False)
    
    print("✅ Resultados salvos em output/sensitivity_*.csv")
    
    # Plotar e resumir
    plot_sensitivity_results(df_lockdown, df_risk)
    print_sensitivity_summary(df_lockdown, df_risk)
