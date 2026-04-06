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
POP_SL = 229000     # População de São Leopoldo/RS (IBGE)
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
        print(f"  BETA EM USO: {beta_calibrated:.6f} (calibrado — São Leopoldo/RS)")
    else:
        print(f"  BETA EM USO: 0.016 (padrão Covasim)")
    print("="*70 + "\n")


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

    # --- 1b. Beta calibrado — ancoragem em São Leopoldo/RS ---
    if beta_calibrated is not None:
        print(f"\n  1b. Beta calibrado (β = {beta_calibrated:.6f}) — São Leopoldo/RS\n")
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

        compare_with_real_data(scenarios_calibrated, csv_path=DATA_PATH)
    else:
        scenarios_calibrated = None
        compare_with_real_data(scenarios_default, csv_path=DATA_PATH)

    # Referência principal para as análises seguintes: beta padrão
    # (garante que H1/H2/H3 são avaliadas em condições controladas)
    scenarios = scenarios_default

    # =========================================================
    # ANÁLISE DE SENSIBILIDADE
    # =========================================================
    print("\n[2] ANÁLISE DE SENSIBILIDADE...\n")

    df_lockdown = run_sensitivity_analysis(
        'lockdown_global', 'Lockdown Reativo', n_runs=N_RUNS
    )
    df_risk = run_sensitivity_analysis(
        'risk_targeted', 'Gêmeo Digital', n_runs=N_RUNS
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
    print_optimization_summary(results_opt)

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
        print(f"  Beta calibrado (São Leopoldo): {beta_calibrated:.6f} → 00_dashboard_beta_calibrado.png")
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
