"""
main.py — Ponto de Entrada Principal

Executa o pipeline completo:
    1. Ajuste exploratório de β a partir de data/sao_leopoldo_covid.csv (o arquivo versionado
       é a série sintética de fallback; ver data/README.md) → usado como cenário de alta transmissão
    2. Simulações Monte Carlo das 3 políticas
    3. Análise de sensibilidade
    4. Otimização multiobjetivo + contrafactuais
    5. Camada espacial + política adaptativa + robustez

Uso:
    python main.py
"""

import sys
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
from src.validate_real_data import compare_with_real_data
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
from src.calibration import EpidemiologicalCalibration
from src.spatial_layer import UrbanGeography
from src.adaptive_policy import PolicyComparison
from src.robustness_analysis import RobustnessTest


# =========================================================
# CONSTANTES
# =========================================================

N_RUNS = 20         # 20 para TCC final; reduzir para 5 apenas em testes rápidos
POP_SL = 217409     # População de São Leopoldo/RS (IBGE)
DATA_PATH = 'data/sao_leopoldo_covid.csv'


# =========================================================
# FUNÇÕES AUXILIARES
# =========================================================

def _calibrate_with_real_data():
    """
    Executa calibração com dados reais do Brasil.io.

    Tenta baixar e preparar dados de São Leopoldo/RS.
    Em caso de falha, usa dados sintéticos e avisa o usuário.

    Retorna:
    --------
    float : beta calibrado para passar ao Covasim
    """

    import os

    # Passo 1: Preparar dataset (baixa se não existir)
    if not os.path.exists(DATA_PATH):
        print("\n  Dataset não encontrado. Baixando do Brasil.io...")
        try:
            from prepare_data import download_and_prepare
            download_and_prepare(output_path=DATA_PATH)
        except Exception as e:
            print(f"  ERRO no download: {e}")
            print("  Prosseguindo com dados sintéticos.")

    # Passo 2: Calibrar
    data_csv = DATA_PATH if os.path.exists(DATA_PATH) else None

    calibrator = EpidemiologicalCalibration(
        real_data_csv=data_csv,
        train_end_day=250,
        test_start_day=251,
        pop_size=POP_SL
    )

    result = calibrator.calibrate(
        initial_params=[0.016, 5.1, 10.0],
        method='Nelder-Mead'
    )

    # Passo 3: Validar
    val_metrics = calibrator.validate_on_holdout()

    # Passo 4: Salvar gráfico
    calibrator.plot_calibration_results()

    beta = calibrator.get_covasim_beta()

    print(f"\n  Beta calibrado: {beta:.6f}")
    print(f"  Correlação holdout: {val_metrics['correlation']:.3f}")
    print(f"  MAE holdout: {val_metrics['mae']:,.1f} casos")

    if not result['success']:
        print("\n  AVISO: Otimizador não convergiu totalmente.")
        print("  Considere aumentar maxiter em calibration.py.")

    return beta


def _print_beta_info(beta_calibrated):
    """Imprime informação sobre o beta em uso."""
    print("\n" + "="*70)
    if beta_calibrated is not None:
        print(f"  BETA EM USO: {beta_calibrated:.6f} (cenário de alta transmissão)")
    else:
        print(f"  BETA EM USO: 0.016 (padrão Covasim)")
    print("="*70 + "\n")


def _run_beta_sweep(zone_assignment, output_dir='output'):
    """
    Curva de degradação do Gêmeo Digital por transmissibilidade (β).

    Para cada β entre o padrão (0.016) e o cenário de alta transmissão (0.039), executa as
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
    BETA_CALIBRADO = 0.039
    betas = [0.016, 0.020, 0.025, 0.030, 0.035, 0.039]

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
                n_runs=10,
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
                   label=f'β alta transmissão ({BETA_CALIBRADO})')
        ax.axvspan(BETA_PADRAO, BETA_CALIBRADO, alpha=0.07, color='orange',
                   label='Regime de transmissão acelerada')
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
    print("\n[PRÉ-PROCESSAMENTO] Calibração com dados reais...\n")
    beta_calibrated = None

    try:
        beta_calibrated = _calibrate_with_real_data()
        print(f"\n  Calibração concluída. Beta = {beta_calibrated:.6f}")
    except Exception as e:
        print(f"\n  Erro na calibração: {e}")
        print("  Prosseguindo com beta padrão do Covasim.")

    _print_beta_info(beta_calibrated)

    # =========================================================
    # CENÁRIOS BASE
    # =========================================================
    print("\n[1] EXECUTANDO CENÁRIOS BASE...\n")

    # Criar distribuição urbana UMA vez — compartilhada entre todas as políticas
    # Zona 0 (centro): 40% | Zonas 1-4 (periferia): 15% cada
    _geography = UrbanGeography(n_zones=5, pop_size=POP_SIZE)
    zone_assignment = _geography.assign_people_to_zones(POP_SIZE)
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
    print_summary_insights(scenarios_default)
    print_summary_table(scenarios_default)
    print_decision_summary(scenarios_default)

    # --- 1b. Cenário de alta transmissão ---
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
                      filename='00_dashboard_beta_calibrado.png')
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
    # A comparação com 'dados reais' (compare_with_real_data → 11_simulacao_vs_real.png)
    # foi desativada: o CSV em data/ é a série sintética de fallback (ver data/README.md).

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

    policy_comp = PolicyComparison(n_days=365, pop_size=10000, beta_calibrated=beta_calibrated)
    results_adaptive = policy_comp.compare_all_policies()
    policy_comp.print_comparison_summary(results_adaptive)
    policy_comp.plot_comparison(results_adaptive)
    print("     ✅ 09_adaptive_policy_comparison.png")

    print("\n  4c. Análise de Robustez e Justiça\n")

    robustness_tester = RobustnessTest(n_zones=5, pop_size=10000)
    df_robustness = robustness_tester.run_robustness_sweep(
        noise_levels=[0.0, 50, 100, 150, 200]
    )
    robustness_tester.print_robustness_summary(df_robustness)
    robustness_tester.plot_robustness_results(df_robustness)
    df_robustness.to_csv('output/robustness_noise_analysis.csv', index=False)
    print("     ✅ 10_robustness_fairness_analysis.png")

    # =========================================================
    # RESUMO FINAL
    # =========================================================
    print("\n" + "="*70)
    print("  SIMULAÇÃO CONCLUÍDA — PIPELINE COMPLETO")
    print("="*70)

    print(f"\n  Beta padrão  (H1/H2/H3): 0.016  → 00_dashboard_beta_padrao.png")
    if beta_calibrated is not None:
        print(f"  β alta transmissão: {beta_calibrated:.6f} → 00_dashboard_beta_calibrado.png")
        print(f"  Comparação lado a lado       → 12_comparacao_beta_padrao_vs_calibrado.png")
        print(f"  Fator subnotificação: 7x (aplicado nos dados reais)")

    print(f"  Rodadas Monte Carlo por política: {N_RUNS}")
    print(f"  Populações simuladas: {10000:,} agentes")
    print(f"  Duração: 365 dias")
    print()


# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":
    main()
