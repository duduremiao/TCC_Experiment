"""
Otimização Multiobjetivo — Nível 2

Busca automática de parâmetros ótimos para policies.
Gera fronteira de Pareto entre objectives.

Métodos:
- Grid search (bruto-força em grid fino)
- Plotagem 3D da fronteira Pareto
"""

import numpy as np
import pandas as pd
from itertools import product
import matplotlib.pyplot as plt
from src.config import (
    RISK_THRESHOLDS_GRID,
    CAPACITY_LIMITS_GRID,
    SEED,
)
from src.simulation import run_scenario


def run_parameter_sweep(policy_type, label, param_grid=None, n_runs=5):
    """
    Executa varredura completa de parâmetros (grid search).
    
    Parâmetros:
    -----------
    policy_type : str
        'lockdown_global' ou 'risk_targeted'
    
    label : str
        Nome descritivo
    
    param_grid : list of float, optional
        Grid de parâmetros a testar.
        Se None, usa predefinido (config.py)
    
    n_runs : int
        Rodadas Monte Carlo por ponto
    
    Retorna:
    --------
    DataFrame com colunas:
        parameter, mean_infections, std_infections,
        mean_pdr, std_pdr, mean_mobility, std_mobility,
        data_cloud, data_edge
    
    Exemplo:
    --------
    >>> df = run_parameter_sweep('risk_targeted', 'Gêmeo Digital', n_runs=5)
    >>> df.to_csv('output/optimization_risk_targeted.csv', index=False)
    """
    
    if param_grid is None:
        if policy_type == 'lockdown_global':
            param_grid = CAPACITY_LIMITS_GRID
            param_name = 'capacity_limit'
        elif policy_type == 'risk_targeted':
            param_grid = RISK_THRESHOLDS_GRID
            param_name = 'risk_threshold'
        else:
            raise ValueError(f"Policy '{policy_type}' não reconhecida")
    else:
        param_name = 'parameter'
    
    results = []
    total = len(param_grid)
    
    print(f"\n🔄 Grid Search: {label} × {total} parâmetros\n")
    
    for idx, param_val in enumerate(param_grid):
        print(f"   [{idx+1}/{total}] {param_name}={param_val:.4f}")
        
        inf_list = []
        pdr_list = []
        mob_list = []
        data_cloud_list = []
        data_edge_list = []
        
        for run_idx in range(n_runs):
            seed = SEED + run_idx
            
            if policy_type == 'lockdown_global':
                res = run_scenario(policy_type, label, seed=seed,
                                 capacity_limit=param_val)
            else:  # risk_targeted
                res = run_scenario(policy_type, label, seed=seed,
                                 risk_threshold=param_val)
            
            inf_list.append(res['cumulative_infections'])
            pdr_list.append(res['pdr_total'])
            mob_list.append(res['mobility_total'])
            data_cloud_list.append(res['data_cloud'])
            data_edge_list.append(res['data_edge'])
        
        results.append({
            'policy': label,
            'parameter': param_name,
            'param_value': param_val,
            'mean_infections': np.mean(inf_list),
            'std_infections': np.std(inf_list),
            'mean_pdr': np.mean(pdr_list),
            'std_pdr': np.std(pdr_list),
            'mean_mobility': np.mean(mob_list),
            'std_mobility': np.std(mob_list),
            'mean_data_cloud': np.mean(data_cloud_list) / (1024*1024),
            'mean_data_edge': np.mean(data_edge_list) / (1024*1024),
        })
    
    return pd.DataFrame(results)


def run_2d_parameter_sweep(policy_type, label, risk_grid=None, capacity_grid=None, n_runs=3):
    """
    Varredura 2D de parâmetros (para policy risk_targeted com ambos parâmetros).
    
    Parâmetros:
    -----------
    policy_type : str
        'risk_targeted' (recomendado)
    
    label : str
        Nome descritivo
    
    risk_grid : list, optional
        Grid de risk_threshold a testar
    
    capacity_grid : list, optional
        Grid de capacity_limit a testar (para lockdown concomitante)
    
    n_runs : int
        Rodadas Monte Carlo por ponto
    
    Retorna:
    --------
    DataFrame com colunas:
        risk_threshold, capacity_limit,
        mean_infections, mean_pdr, mean_mobility,
        mean_data_cloud, mean_data_edge
    
    Nota:
    -----
    Varredura 2D é MUITO MAIS CARA computacionalmente.
    Apenas use com n_runs baixo (2-3) para exploração.
    Para produção, faça isso em cluster/GPU.
    """
    
    if risk_grid is None:
        risk_grid = RISK_THRESHOLDS_GRID
    if capacity_grid is None:
        capacity_grid = CAPACITY_LIMITS_GRID
    
    results = []
    total = len(risk_grid) * len(capacity_grid)
    count = 0
    
    print(f"\n🔄 Grid Search 2D: {label}")
    print(f"   {len(risk_grid)} × {len(capacity_grid)} = {total} combinações")
    print(f"   {total} × {n_runs} rodadas = {total * n_runs} simulações 😬\n")
    
    for risk_val, capacity_val in product(risk_grid, capacity_grid):
        count += 1
        print(f"   [{count}/{total}] risk={risk_val:.2f}, capacity={capacity_val:.4f}")
        
        inf_list = []
        pdr_list = []
        mob_list = []
        data_cloud_list = []
        data_edge_list = []
        
        for run_idx in range(n_runs):
            seed = SEED + run_idx
            
            res = run_scenario(policy_type, label, seed=seed,
                             risk_threshold=risk_val,
                             capacity_limit=capacity_val)
            
            inf_list.append(res['cumulative_infections'])
            pdr_list.append(res['pdr_total'])
            mob_list.append(res['mobility_total'])
            data_cloud_list.append(res['data_cloud'])
            data_edge_list.append(res['data_edge'])
        
        results.append({
            'risk_threshold': risk_val,
            'capacity_limit': capacity_val,
            'mean_infections': np.mean(inf_list),
            'mean_pdr': np.mean(pdr_list),
            'mean_mobility': np.mean(mob_list),
            'mean_data_cloud': np.mean(data_cloud_list) / (1024*1024),
            'mean_data_edge': np.mean(data_edge_list) / (1024*1024),
        })
    
    return pd.DataFrame(results)


def plot_pareto_frontier_3d(df_lockdown, df_risk, output_dir='output'):
    """
    Plota fronteira de Pareto em dois planos 2D (mais legível em PDF/impressão):
    - Esquerda:  Infecções × PDR
    - Direita:   PDR × Mobilidade
    """
    import os
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        'Fronteira de Pareto — 2 Planos Objetivos\n(PDR ↓ | Infecções ↓ | Mobilidade ↑)',
        fontsize=13, fontweight='bold'
    )

    kw_lock = dict(c='red',   s=120, marker='s', alpha=0.8,
                   edgecolors='black', linewidth=1.5, label='Lockdown')
    kw_risk = dict(c='green', s=120, marker='^', alpha=0.8,
                   edgecolors='black', linewidth=1.5, label='Gêmeo Digital')

    # ── Plano 1: Infecções × PDR ──────────────────────────────────────────────
    ax1.scatter(df_lockdown['mean_pdr'], df_lockdown['mean_infections'], **kw_lock)
    ax1.scatter(df_risk['mean_pdr'],     df_risk['mean_infections'],     **kw_risk)
    ax1.set_xlabel('PDR — Person-Days under Restriction (Custo Social) →',
                   fontweight='bold', fontsize=10)
    ax1.set_ylabel('Total de Infecções →', fontweight='bold', fontsize=10)
    ax1.set_title('Plano 1: Infecções × PDR\n(canto inferior esquerdo = melhor)',
                  fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    # Seta indicando região ideal
    ax1.annotate('← Ideal\n(menor PDR\n+ menos inf.)',
                 xy=(0.05, 0.08), xycoords='axes fraction',
                 fontsize=8, color='navy', style='italic',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8))

    # ── Plano 2: PDR × Mobilidade ─────────────────────────────────────────────
    ax2.scatter(df_lockdown['mean_pdr'], df_lockdown['mean_mobility'], **kw_lock)
    ax2.scatter(df_risk['mean_pdr'],     df_risk['mean_mobility'],     **kw_risk)
    ax2.set_xlabel('PDR — Person-Days under Restriction (Custo Social) →',
                   fontweight='bold', fontsize=10)
    ax2.set_ylabel('Mobilidade Acumulada ↑', fontweight='bold', fontsize=10)
    ax2.set_title('Plano 2: PDR × Mobilidade\n(canto superior esquerdo = melhor)',
                  fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.annotate('← Ideal\n(menor PDR\n+ maior mob.)',
                 xy=(0.02, 0.55), xycoords='axes fraction',
                 fontsize=8, color='navy', style='italic',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8))

    plt.tight_layout()
    plt.savefig(f'{output_dir}/02_pareto_frontier_3d.png', dpi=300, bbox_inches='tight')
    print(f"\n[OK] Fronteira Pareto (2D) salva: {output_dir}/02_pareto_frontier_3d.png")
    plt.close()


def plot_optimization_heatmaps(df_lockdown, df_risk, output_dir='output'):
    """
    Plota heatmaps 1D comparando políticas.
    
    Parâmetros:
    -----------
    df_lockdown : DataFrame
        Sweep de capacity_limit
    
    df_risk : DataFrame
        Sweep de risk_threshold
    
    output_dir : str
        Diretório de saída
    """
    
    import os
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle('Otimização de Parâmetros — Análise Completa', 
                 fontsize=14, fontweight='bold')
    
    # ===== LINHA 1: LOCKDOWN =====
    
    # Plot 1: Infecções vs capacity_limit
    ax = axes[0, 0]
    ax.plot(df_lockdown['param_value'], df_lockdown['mean_infections'], 
           'o-', color='red', linewidth=2.5, markersize=8, label='Lockdown')
    ax.fill_between(df_lockdown['param_value'],
                    df_lockdown['mean_infections'] - df_lockdown['std_infections'],
                    df_lockdown['mean_infections'] + df_lockdown['std_infections'],
                    color='red', alpha=0.2)
    ax.set_xlabel('capacity_limit', fontweight='bold')
    ax.set_ylabel('Infecções', fontweight='bold')
    ax.set_title('1. Infecções vs Threshold (Lockdown)', fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Plot 2: PDR vs capacity_limit
    ax = axes[0, 1]
    ax.plot(df_lockdown['param_value'], df_lockdown['mean_pdr'],
           's-', color='orange', linewidth=2.5, markersize=8)
    ax.fill_between(df_lockdown['param_value'],
                    df_lockdown['mean_pdr'] - df_lockdown['std_pdr'],
                    df_lockdown['mean_pdr'] + df_lockdown['std_pdr'],
                    color='orange', alpha=0.2)
    ax.set_xlabel('capacity_limit', fontweight='bold')
    ax.set_ylabel('PDR', fontweight='bold')
    ax.set_title('2. Custo Social vs Threshold', fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Mobilidade vs capacity_limit
    ax = axes[0, 2]
    ax.plot(df_lockdown['param_value'], df_lockdown['mean_mobility'],
           '^-', color='purple', linewidth=2.5, markersize=8)
    ax.fill_between(df_lockdown['param_value'],
                    df_lockdown['mean_mobility'] - df_lockdown['std_mobility'],
                    df_lockdown['mean_mobility'] + df_lockdown['std_mobility'],
                    color='purple', alpha=0.2)
    ax.set_xlabel('capacity_limit', fontweight='bold')
    ax.set_ylabel('Mobilidade', fontweight='bold')
    ax.set_title('3. Qualidade de Vida vs Threshold', fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # ===== LINHA 2: RISK_TARGETED =====
    
    # Plot 4: Infecções vs risk_threshold
    ax = axes[1, 0]
    ax.plot(df_risk['param_value'], df_risk['mean_infections'],
           'o-', color='green', linewidth=2.5, markersize=8, label='Gêmeo Digital')
    ax.fill_between(df_risk['param_value'],
                    df_risk['mean_infections'] - df_risk['std_infections'],
                    df_risk['mean_infections'] + df_risk['std_infections'],
                    color='green', alpha=0.2)
    ax.set_xlabel('risk_threshold', fontweight='bold')
    ax.set_ylabel('Infecções', fontweight='bold')
    ax.set_title('4. Infecções vs Risk Threshold', fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Plot 5: PDR vs risk_threshold
    ax = axes[1, 1]
    ax.plot(df_risk['param_value'], df_risk['mean_pdr'],
           's-', color='darkgreen', linewidth=2.5, markersize=8)
    ax.fill_between(df_risk['param_value'],
                    df_risk['mean_pdr'] - df_risk['std_pdr'],
                    df_risk['mean_pdr'] + df_risk['std_pdr'],
                    color='green', alpha=0.2)
    ax.set_xlabel('risk_threshold', fontweight='bold')
    ax.set_ylabel('PDR', fontweight='bold')
    ax.set_title('5. Custo Social vs Risk Threshold', fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Plot 6: Mobilidade vs risk_threshold
    ax = axes[1, 2]
    ax.plot(df_risk['param_value'], df_risk['mean_mobility'],
           '^-', color='teal', linewidth=2.5, markersize=8)
    ax.fill_between(df_risk['param_value'],
                    df_risk['mean_mobility'] - df_risk['std_mobility'],
                    df_risk['mean_mobility'] + df_risk['std_mobility'],
                    color='teal', alpha=0.2)
    ax.set_xlabel('risk_threshold', fontweight='bold')
    ax.set_ylabel('Mobilidade', fontweight='bold')
    ax.set_title('6. Qualidade de Vida vs Risk Threshold', fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/03_optimization_heatmaps.png', dpi=300, bbox_inches='tight')
    print(f"✅ Heatmaps de otimização salvos: {output_dir}/03_optimization_heatmaps.png")
    plt.close()


def identify_pareto_optimal(df_lockdown, df_risk):
    """
    Identifica pontos Pareto-ótimos em cada política.
    
    Retorna:
    --------
    dict : {
        'lockdown_optimal': index do melhor ponto,
        'risk_optimal': index do melhor ponto,
        'pareto_set': lista de (policy, param_value, score)
    }
    """
    
    results = {}
    
    # Lockdown: minimizar (PDR, infecções); maximizar mobilidade
    df_lockdown['score_lockdown'] = (
        (df_lockdown['mean_pdr'] / df_lockdown['mean_pdr'].max()) * 0.4 +
        (df_lockdown['mean_infections'] / df_lockdown['mean_infections'].max()) * 0.4 +
        (1 - df_lockdown['mean_mobility'] / df_lockdown['mean_mobility'].max()) * 0.2
    )
    best_lockdown_idx = df_lockdown['score_lockdown'].idxmin()
    results['lockdown_optimal'] = {
        'index': best_lockdown_idx,
        'param_value': df_lockdown.loc[best_lockdown_idx, 'param_value'],
        'score': df_lockdown.loc[best_lockdown_idx, 'score_lockdown'],
        'infections': df_lockdown.loc[best_lockdown_idx, 'mean_infections'],
        'pdr': df_lockdown.loc[best_lockdown_idx, 'mean_pdr'],
        'mobility': df_lockdown.loc[best_lockdown_idx, 'mean_mobility'],
    }
    
    # Risk Targeted: similar
    df_risk['score_risk'] = (
        (df_risk['mean_pdr'] / df_risk['mean_pdr'].max()) * 0.4 +
        (df_risk['mean_infections'] / df_risk['mean_infections'].max()) * 0.4 +
        (1 - df_risk['mean_mobility'] / df_risk['mean_mobility'].max()) * 0.2
    )
    best_risk_idx = df_risk['score_risk'].idxmin()
    results['risk_optimal'] = {
        'index': best_risk_idx,
        'param_value': df_risk.loc[best_risk_idx, 'param_value'],
        'score': df_risk.loc[best_risk_idx, 'score_risk'],
        'infections': df_risk.loc[best_risk_idx, 'mean_infections'],
        'pdr': df_risk.loc[best_risk_idx, 'mean_pdr'],
        'mobility': df_risk.loc[best_risk_idx, 'mean_mobility'],
    }
    
    return results


def print_optimization_summary(results_optimal, beta_used=None):
    """
    Imprime sumário de otimização.

    Parâmetros:
    -----------
    results_optimal : dict
        Resultado de identify_pareto_optimal()
    beta_used : float or None
        Beta de transmissão usado no sweep. None = padrão Covasim (0.016).
    """

    print("\n" + "="*100)
    print("🏆 RESULTADOS DE OTIMIZAÇÃO — PONTOS ÓTIMOS")
    if beta_used is not None:
        print(f"   [beta calibrado = {beta_used:.6f} — São Leopoldo/RS]")
    else:
        print(f"   [beta padrão Covasim = 0.016]")
    print("="*100)
    
    print("\n🔴 LOCKDOWN GLOBAL — Configuração Ótima")
    opt = results_optimal['lockdown_optimal']
    print(f"   capacity_limit = {opt['param_value']:.4f}")
    print(f"   Infecções: {int(opt['infections']):,}")
    print(f"   PDR: {int(opt['pdr']):,}")
    print(f"   Mobilidade: {int(opt['mobility']):,}")
    print(f"   Score composto: {opt['score']:.4f}")
    
    print("\n🟢 GÊMEO DIGITAL — Configuração Ótima")
    opt = results_optimal['risk_optimal']
    print(f"   risk_threshold = {opt['param_value']:.2f}")
    print(f"   Infecções: {int(opt['infections']):,}")
    print(f"   PDR: {int(opt['pdr']):,}")
    print(f"   Mobilidade: {int(opt['mobility']):,}")
    print(f"   Score composto: {opt['score']:.4f}")
    
    print("\n💡 COMPARAÇÃO")
    ld = results_optimal['lockdown_optimal']
    rd = results_optimal['risk_optimal']
    
    pdr_savings = ((ld['pdr'] - rd['pdr']) / ld['pdr'] * 100) if ld['pdr'] > 0 else 0
    inf_diff = ((rd['infections'] - ld['infections']) / ld['infections'] * 100) if ld['infections'] > 0 else 0
    mob_gain = ((rd['mobility'] - ld['mobility']) / ld['mobility'] * 100) if ld['mobility'] > 0 else 0
    
    print(f"   PDR: Gêmeo reduz {pdr_savings:.1f}% vs Lockdown")
    print(f"   Infecções: Gêmeo aumenta {inf_diff:+.1f}% vs Lockdown")
    print(f"   Mobilidade: Gêmeo ganha {mob_gain:+.1f}% vs Lockdown")
    
    if pdr_savings > 30 and abs(inf_diff) < pdr_savings:
        print(f"\n   ✅ TRADE-OFF FAVORÁVEL: Vale implementar Gêmeo Digital!")
    
    print("\n" + "="*100 + "\n")


if __name__ == '__main__':
    print("\n🧪 TESTE: Optimization Module\n")
    
    # Exemplo de uso (comentado para não executar automaticamente)
    # df_lockdown = run_parameter_sweep('lockdown_global', 'Lockdown Reativo', n_runs=3)
    # df_risk = run_parameter_sweep('risk_targeted', 'Gêmeo Digital', n_runs=3)
    # 
    # df_lockdown.to_csv('output/opt_lockdown.csv', index=False)
    # df_risk.to_csv('output/opt_risk.csv', index=False)
    # 
    # plot_pareto_frontier_3d(df_lockdown, df_risk)
    # plot_optimization_heatmaps(df_lockdown, df_risk)
    # 
    # results = identify_pareto_optimal(df_lockdown, df_risk)
    # print_optimization_summary(results)
    
    print("Importar run_parameter_sweep() para usar em main.py")
