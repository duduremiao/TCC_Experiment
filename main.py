"""
main.py — Ponto de Entrada Principal

Executa o pipeline completo:
    1. Calibração com dados reais de São Leopoldo/RS
    2. Simulações Monte Carlo das 3 políticas
    3. Análise de sensibilidade
    4. Otimização multiobjetivo + contrafactuais
    5. Camada espacial + política adaptativa + robustez

Uso:
    python main.py
"""

import sys
import os
import numpy as np

from src.config import POP_SIZE
from src.simulation import run_monte_carlo
from src.analysis import (
    save_and_plot,
    print_summary_insights,
    print_summary_table,
    save_and_plot_level2_metrics,
    print_level2_metrics,
    plot_beta_sensitivity_comparison,
    print_beta_comparison_summary
)
from src.decision_criteria import print_decision_summary
from src.sensitivity_analysis import (
    run_sensitivity_analysis,
    plot_sensitivity_results,
    print_sensitivity_summary
)
from src.optimization import (
    run_parameter_sweep,
    plot_pareto_frontier_3d,
    plot_optimization_heatmaps,
    identify_pareto_optimal,
    print_optimization_summary
)
from src.contrafactual_scenarios import (
    run_all_contrafactual_scenarios,
    plot_contrafactual_comparison,
    print_contrafactual_summary
)
from src.spatial_layer import UrbanGeography
from src.adaptive_policy import PolicyComparison
from src.robustness_covasim import run_robustness
from src.config import BETA_HIGH
import src.config as cfg
import json, os


# =========================================================
# CONSTANTES
# =========================================================

N_RUNS = int(os.environ.get("GEDRI_N_RUNS", 20))  # 20 para resultados finais
POP_SL = 217409     # População de São Leopoldo/RS (IBGE)
DATA_PATH = 'data/sao_leopoldo_covid_real.csv'


# =========================================================
# FUNÇÕES AUXILIARES
# =========================================================

def _describe_real_data():
    """
    Série real de São Leopoldo/RS (wcota/covid19br), só para contexto.

    A versão anterior calibrava β com um SEIR determinístico sobre um arquivo
    que, na prática, era o fallback SINTÉTICO de prepare_data.py (o download
    nunca tinha funcionado). Além disso, o β do SEIR (taxa diária por população)
    não é a mesma grandeza que o β do Covasim (probabilidade por contato).
    Com a série real, nenhum β constante do Covasim reproduz a curva do
    município, e o melhor ajuste fica ABAIXO do padrão (≈0.005–0.007).
    Por isso β = 0.038665 é mantido apenas como cenário de alta transmissão.
    """
    import pandas as pd
    if not os.path.exists(DATA_PATH):
        from prepare_data import download_and_prepare
        download_and_prepare(output_path=DATA_PATH)
    df = pd.read_csv(DATA_PATH)
    peak = df.loc[df['daily_cases'].idxmax()]
    print(f"  Série real: {df['date'].iloc[0]} → {df['date'].iloc[-1]} | "
          f"{df['cumulative_cases'].iloc[-1]:,} casos | "
          f"{df['cumulative_deaths'].iloc[-1]:,} óbitos | "
          f"pico {int(peak['daily_cases'])} em {peak['date']}")


def _run_quarantine_duration_sensitivity(zone_assignment, durations=(7, 10, 14),
                                         n_runs=N_RUNS):
    """Sensibilidade à duração da quarentena individual (β padrão)."""
    print("\n[5] SENSIBILIDADE À DURAÇÃO DA QUARENTENA...\n")
    rows = []
    original = cfg.QUARANTINE_DAYS
    for d in durations:
        cfg.QUARANTINE_DAYS = d
        res = run_monte_carlo('risk_targeted', f'Gêmeo Digital ({d} d)',
                              n_runs=n_runs, zone_assignment=zone_assignment)
        rows.append(dict(days=d, infections=res['mean_inf_total'],
                         infections_std=res['std_inf_total'],
                         pdr=res['mean_pdr_total'], pdr_std=res['std_pdr_total'],
                         hospital_peak=res['mean_hospital_peak']))
    cfg.QUARANTINE_DAYS = original
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv('output/quarantine_duration_sensitivity.csv', index=False)
    print(df.to_string(index=False))
    return df


def _run_beta_sweep(zone_assignment, output_dir='output'):
    """
    Curva de degradação do Gêmeo Digital por transmissibilidade (β).

    Para cada β entre o padrão (0.016) e o calibrado (0.039), executa as
    3 políticas com n_runs=10 e registra como infecções e PDR evoluem.

    Identifica visualmente o β crítico onde o Gêmeo Digital começa a perder
    vantagem relativa frente ao Lockdown — transformando a limitação em
    descoberta quantificada.

    Salva:
        output/13_degradacao_beta_sweep.png
        output/beta_sweep_results.csv
    """
    import matplotlib.pyplot as plt
    import pandas as pd
    import os

    os.makedirs(output_dir, exist_ok=True)

    BETA_PADRAO    = 0.016
    BETA_CALIBRADO = BETA_HIGH
    betas = [0.016, 0.020, 0.025, 0.030, 0.035, BETA_HIGH]

    policies = [
        ('no_action',       'Sem Controle'),
        ('lockdown_global', 'Lockdown Reativo'),
        ('risk_targeted',   'Gemeo Digital (Proposto)'),
    ]
    colors = ['blue', 'orange', 'green']

    print("\n[1c] CURVA DE DEGRADACAO POR BETA...\n")

    records = []
    results_by_policy = {
        label: {'betas': [], 'infections': [], 'pdr': []}
        for _, label in policies
    }

    for beta in betas:
        print(f"  beta_sweep: b = {beta:.3f}")
        for policy_name, label in policies:
            res = run_monte_carlo(
                policy_name, label,
                n_runs=N_RUNS,
                beta_calibrated=beta,
                zone_assignment=zone_assignment
            )
            results_by_policy[label]['betas'].append(beta)
            results_by_policy[label]['infections'].append(res['mean_inf_total'])
            results_by_policy[label]['pdr'].append(res['mean_pdr_total'])
            records.append({
                'beta':             beta,
                'policy':           label,
                'mean_infections':  res['mean_inf_total'],
                'mean_pdr':         res['mean_pdr_total'],
                'mean_hospital_peak': res['mean_hospital_peak'],
            })

    # Salvar CSV
    df = pd.DataFrame(records)
    df.to_csv(f'{output_dir}/beta_sweep_results.csv', index=False)
    print(f"  CSV salvo: {output_dir}/beta_sweep_results.csv")

    # Resumo terminal
    print("\n" + "=" * 70)
    print("  RESULTADO — CURVA DE DEGRADACAO POR BETA")
    print("=" * 70)
    print(f"  {'β':>6}  {'Sem Controle':>14}  {'Lockdown':>14}  {'Gemeo Digital':>14}")
    print("  " + "-" * 54)
    for beta in betas:
        row = {p: None for p in [label for _, label in policies]}
        for _, label in policies:
            vals = results_by_policy[label]
            idx = vals['betas'].index(beta)
            row[label] = vals['infections'][idx]
        vals_line = "  ".join(
            f"{int(row[label]):>14,}" for _, label in policies
        )
        print(f"  {beta:>6.3f}  {vals_line}")
    print("=" * 70 + "\n")

    # Plotar
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        'Curva de Degradacao do Gemeo Digital por Transmissibilidade (β)',
        fontsize=13, fontweight='bold'
    )

    for (_, label), color in zip(policies, colors):
        data = results_by_policy[label]
        ax1.plot(data['betas'], data['infections'], 'o-',
                 color=color, linewidth=2.5, markersize=7, label=label)
        ax2.plot(data['betas'], data['pdr'], 'o-',
                 color=color, linewidth=2.5, markersize=7, label=label)

    for ax in (ax1, ax2):
        ax.axvline(x=BETA_PADRAO, color='gray', linestyle='--', linewidth=1.5,
                   label=f'β padrão Covasim ({BETA_PADRAO})')
        ax.axvline(x=BETA_CALIBRADO, color='darkred', linestyle='--', linewidth=1.5,
                   label=f'High-transmission scenario ({BETA_CALIBRADO:.3f})')
        ax.axvspan(BETA_PADRAO, BETA_CALIBRADO, alpha=0.07, color='orange',
                   label='β range tested')
        ax.set_xlabel('Taxa de transmissão (β)', fontweight='bold', fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)

    ax1.set_ylabel('Total de Infecções', fontweight='bold', fontsize=11)
    ax1.set_title('Infecções × β\n(Gemeo Digital degrada mais rapido que Lockdown)',
                  fontweight='bold')

    ax2.set_ylabel('PDR — Person-Days under Restriction', fontweight='bold', fontsize=11)
    ax2.set_title('Custo Social × β\n(PDR do Lockdown cresce com β)',
                  fontweight='bold')

    plt.tight_layout()
    plt.savefig(f'{output_dir}/13_degradacao_beta_sweep.png', dpi=300, bbox_inches='tight')
    print(f"  Grafico salvo: {output_dir}/13_degradacao_beta_sweep.png")
    plt.close()


# =========================================================
# FUNÇÃO PRINCIPAL
# =========================================================

def main():
    """Executa o pipeline completo do TCC."""

    print("\n" + "="*70)
    print("  SIMULAÇÃO TCC — GÊMEO DIGITAL PARA POLÍTICAS DE QUARENTENA")
    print("="*70)

    # =========================================================
    # CALIBRAÇÃO COM DADOS REAIS
    # =========================================================
    print("\n[PRÉ-PROCESSAMENTO] Série real de São Leopoldo/RS (contexto)...\n")
    os.makedirs('output', exist_ok=True)
    _describe_real_data()
    beta_calibrated = BETA_HIGH   # cenário de alta transmissão, NÃO calibrado
    summary = {}

    # =========================================================
    # CENÁRIOS BASE
    # =========================================================
    print("\n[1] EXECUTANDO CENÁRIOS BASE...\n")

    # Criar distribuição urbana UMA vez — compartilhada entre todas as políticas
    # Zona 0 (centro): 40% | Zonas 1-4 (periferia): 15% cada
    np.random.seed(42)   # distribuição urbana reprodutível
    _geography = UrbanGeography(n_zones=5, pop_size=POP_SIZE)
    zone_assignment = _geography.assign_people_to_zones(POP_SIZE)
    import src.simulation as _simmod
    _simmod._DEFAULT_ZONES = np.asarray(zone_assignment)   # mesma cidade em todos os blocos
    print(f"  Distribuição urbana: Centro={_geography.population_distribution[0]*100:.0f}% | "
          f"Periferia={_geography.population_distribution[1]*100:.0f}% cada zona\n")

    # --- 1a. Beta padrão Covasim (β = 0.016) — valida H1/H2/H3 ---
    print("  1a. Beta padrão (β = 0.016) — validação de H1/H2/H3\n")
    scenarios_default = []
    for policy, label in [
        ('no_action',      'Sem Controle'),
        ('lockdown_global','Lockdown Reativo'),
        ('risk_targeted',  'Gêmeo Digital (Proposto)'),
    ]:
        scenarios_default.append(run_monte_carlo(
            policy, label,
            n_runs=N_RUNS,
            beta_calibrated=None,
            zone_assignment=zone_assignment
        ))

    save_and_plot(scenarios_default,
                  filename='00_dashboard_beta_padrao.png')
    summary['beta_default'] = {sc['label']: dict(
        infections=sc['mean_inf_total'], infections_std=sc['std_inf_total'],
        pdr=sc['mean_pdr_total'], pdr_std=sc['std_pdr_total'],
        mobility=sc['mean_mobility_total'] if 'mean_mobility_total' in sc else None,
        hospital_mean=float(np.mean(sc['hospital_occupancy'])),
        hospital_peak=sc['mean_hospital_peak'],
        data_cloud=sc.get('mean_data_cloud'), data_edge=sc.get('mean_data_edge'),
        reversals=float(sc['policy_reversals'][-1]))
        for sc in scenarios_default}
    print_summary_insights(scenarios_default)
    print_summary_table(scenarios_default)
    print_decision_summary(scenarios_default)

    # --- 1b. Beta calibrado — ancoragem em São Leopoldo/RS ---
    if beta_calibrated is not None:
        print(f"\n  1b. Cenário de alta transmissão (β = {beta_calibrated:.6f})\n")
        scenarios_calibrated = []
        for policy, label in [
            ('no_action',      'Sem Controle'),
            ('lockdown_global','Lockdown Reativo'),
            ('risk_targeted',  'Gêmeo Digital (Proposto)'),
        ]:
            scenarios_calibrated.append(run_monte_carlo(
                policy, label,
                n_runs=N_RUNS,
                beta_calibrated=beta_calibrated,
                zone_assignment=zone_assignment
            ))

        save_and_plot(scenarios_calibrated,
                      filename='00_dashboard_beta_alto.png')
        summary['beta_high'] = {sc['label']: dict(
            infections=sc['mean_inf_total'], infections_std=sc['std_inf_total'],
            pdr=sc['mean_pdr_total'], pdr_std=sc['std_pdr_total'],
            hospital_mean=float(np.mean(sc['hospital_occupancy'])),
            hospital_peak=sc['mean_hospital_peak'])
            for sc in scenarios_calibrated}
        print_summary_insights(scenarios_calibrated)
        print_summary_table(scenarios_calibrated)

        # Comparação lado a lado + tabela interpretativa
        plot_beta_sensitivity_comparison(
            scenarios_default, scenarios_calibrated,
            beta_calibrated=beta_calibrated
        )
        print_beta_comparison_summary(
            scenarios_default, scenarios_calibrated,
            beta_calibrated=beta_calibrated
        )

        _run_beta_sweep(zone_assignment)
    else:
        scenarios_calibrated = None

    # Referência principal para as análises seguintes: beta padrão
    # (garante que H1/H2/H3 são avaliadas em condições controladas)
    scenarios = scenarios_default

    # =========================================================
    # ANÁLISE DE SENSIBILIDADE
    # =========================================================
    print("\n[2] ANÁLISE DE SENSIBILIDADE...\n")

    # beta_calibrated=None fixo: sensibilidade varia threshold/capacity_limit,
    # não o regime epidemiológico — β padrão isola o efeito dos parâmetros de controle.
    df_lockdown = run_sensitivity_analysis(
        'lockdown_global', 'Lockdown Reativo', n_runs=N_RUNS,
        beta_calibrated=None
    )
    df_risk = run_sensitivity_analysis(
        'risk_targeted', 'Gêmeo Digital', n_runs=N_RUNS,
        beta_calibrated=None
    )

    df_lockdown.to_csv('output/sensitivity_lockdown.csv', index=False)
    df_risk.to_csv('output/sensitivity_risk_targeted.csv', index=False)

    plot_sensitivity_results(df_lockdown, df_risk)
    print_sensitivity_summary(df_lockdown, df_risk)

    # =========================================================
    # OTIMIZAÇÃO MULTIOBJETIVO + CONTRAFACTUAIS
    # =========================================================
    print("\n[3] OTIMIZAÇÃO MULTIOBJETIVO + CONTRAFACTUAIS...\n")

    print("  3a. Otimização Multiobjetivo\n")

    df_opt_lockdown = run_parameter_sweep(
        'lockdown_global', 'Lockdown Reativo', n_runs=N_RUNS
    )
    df_opt_risk = run_parameter_sweep(
        'risk_targeted', 'Gêmeo Digital', n_runs=N_RUNS
    )

    df_opt_lockdown.to_csv('output/optimization_lockdown.csv', index=False)
    df_opt_risk.to_csv('output/optimization_risk_targeted.csv', index=False)

    plot_pareto_frontier_3d(df_opt_lockdown, df_opt_risk)
    plot_optimization_heatmaps(df_opt_lockdown, df_opt_risk)

    results_opt = identify_pareto_optimal(df_opt_lockdown, df_opt_risk)
    # beta_used=None: otimização usa beta padrão (0.016) para comparabilidade interna
    print_optimization_summary(results_opt, beta_used=None)

    print("\n  3b. Cenários Contrafactuais\n")

    policy_scenarios = {
        'no_action': 'Sem Controle',
        'lockdown_global': 'Lockdown Reativo',
        'risk_targeted': 'Gêmeo Digital'
    }

    results_cf = run_all_contrafactual_scenarios(
        policy_scenarios, n_runs=N_RUNS
    )

    for scenario_key, df in results_cf.items():
        df.to_csv(f'output/contrafactual_{scenario_key}.csv', index=False)

    plot_contrafactual_comparison(results_cf)
    print_contrafactual_summary(results_cf)

    print_level2_metrics(scenarios)
    save_and_plot_level2_metrics({'base': scenarios})

    # =========================================================
    # CAMADA ESPACIAL + POLÍTICA ADAPTATIVA + ROBUSTEZ
    # =========================================================
    print("\n[4] CAMADA ESPACIAL + POLÍTICA ADAPTATIVA + ROBUSTEZ...\n")

    print("  4a. Camada Espacial Avançada\n")

    geography = UrbanGeography(n_zones=5, pop_size=10000)
    print(f"     Zonas criadas: {geography.n_zones}")
    print(f"     Centro (Z0):   {geography.population_distribution[0]*100:.0f}%")

    zone_assignment_spatial = geography.assign_people_to_zones(1000)
    geography.simulate_mobility(zone_assignment_spatial)
    geography.plot_geography()
    print("     ✅ 08_spatial_geography.png")

    print("\n  4b. Política Adaptativa Temporal\n")

    # SEIR agregado (qualitativo); usa β padrão
    policy_comp = PolicyComparison(n_days=365, pop_size=10000, beta_calibrated=None)
    results_adaptive = policy_comp.compare_all_policies()
    policy_comp.print_comparison_summary(results_adaptive)
    policy_comp.plot_comparison(results_adaptive)
    print("     ✅ 09_adaptive_policy_comparison.png")

    print("\n  4c. Análise de Robustez e Justiça\n")

    df_rob, rob_summary = run_robustness(noise_levels=[0, 50, 100, 150, 200],
                                         n_runs=N_RUNS)
    df_rob.to_csv('output/robustness_covasim_runs.csv', index=False)
    rob_summary.to_csv('output/robustness_covasim_summary.csv')
    print(rob_summary.round(4).to_string())
    summary['robustness'] = {int(k): {c: float(v) for c, v in
                             df_rob[df_rob.noise == k].mean().items()}
                             for k in df_rob.noise.unique()}

    df_qd = _run_quarantine_duration_sensitivity(zone_assignment)
    summary['quarantine_duration'] = df_qd.to_dict(orient='records')
    with open('output/summary.json', 'w') as f:
        json.dump(summary, f, indent=2, default=float)

    # =========================================================
    # RESUMO FINAL
    # =========================================================
    print("\n" + "="*70)
    print("  SIMULAÇÃO CONCLUÍDA — PIPELINE COMPLETO")
    print("="*70)

    print(f"\n  Beta padrão  (H1/H2/H3): 0.016  → 00_dashboard_beta_padrao.png")
    if beta_calibrated is not None:
        print(f"  Cenário alta transmissão: {beta_calibrated:.6f} → 00_dashboard_beta_alto.png")

    print(f"  Rodadas Monte Carlo por política: {N_RUNS}")
    print(f"  Populações simuladas: {10000:,} agentes")
    print(f"  Duração: 365 dias")
    print()


# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":
    main()
