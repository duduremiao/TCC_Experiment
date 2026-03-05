"""
main.py — Ponto de Entrada Principal

Fluxo completo:
    1. (Opcional) Calibração com dados reais de São Leopoldo/RS
    2. Simulações Monte Carlo das 3 políticas
    3. Análise de sensibilidade (Nível 1)
    4. Otimização multiobjetivo + contrafactuais (Nível 2)
    5. Calibração + camada espacial + política adaptativa + robustez (Nível 3)

Uso:
    python main.py              → Apenas simulações base
    python main.py sensitivity  → Base + sensibilidade
    python main.py level2       → Base + sensibilidade + otimização + contrafactuais
    python main.py level3       → Pipeline completo (inclui calibração real)
"""

import sys
import numpy as np

from src.simulation import run_monte_carlo
from src.analysis import (
    save_and_plot,
    print_summary_insights,
    print_summary_table,
    save_and_plot_level2_metrics
)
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

N_RUNS = 5          # 5 para testes; 20-50 para TCC final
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

def main(run_sensitivity=False, run_level2=False, run_level3=False):
    """
    Executa simulação TCC com comparação de políticas.

    Parâmetros:
    -----------
    run_sensitivity : bool
        Se True, executa análise de sensibilidade (Nível 1).

    run_level2 : bool
        Se True, executa otimização + contrafactuais (Nível 2).

    run_level3 : bool
        Se True, executa calibração real + spatial + adaptive + robustez (Nível 3).
        A calibração com dados reais é executada APENAS no Nível 3,
        ancorado em dados de COVID-19 de São Leopoldo/RS (Brasil.io).
    """

    print("\n" + "="*70)
    print("  SIMULAÇÃO TCC — GÊMEO DIGITAL PARA POLÍTICAS DE QUARENTENA")
    print("="*70)

    # =========================================================
    # CALIBRAÇÃO (apenas level3)
    # =========================================================
    beta_calibrated = None  # None = usa padrão do Covasim

    if run_level3:
        print("\n[PRÉ-PROCESSAMENTO] Calibração com dados reais...\n")
        try:
            beta_calibrated = _calibrate_with_real_data()
            print(f"\n  ✅ Calibração concluída. Beta = {beta_calibrated:.6f}")
        except Exception as e:
            print(f"\n  ⚠️  Erro na calibração: {e}")
            print("  Prosseguindo com beta padrão do Covasim.")
            beta_calibrated = None

    _print_beta_info(beta_calibrated)

    # =========================================================
    # CENÁRIOS BASE (todas as execuções)
    # =========================================================
    print("\n[1] EXECUTANDO CENÁRIOS BASE...\n")

    scenarios = []
    scenarios.append(run_monte_carlo(
        'no_action', 'Sem Controle',
        n_runs=N_RUNS,
        beta_calibrated=beta_calibrated
    ))
    scenarios.append(run_monte_carlo(
        'lockdown_global', 'Lockdown Reativo',
        n_runs=N_RUNS,
        beta_calibrated=beta_calibrated
    ))
    scenarios.append(run_monte_carlo(
        'risk_targeted', 'Gêmeo Digital (Proposto)',
        n_runs=N_RUNS,
        beta_calibrated=beta_calibrated
    ))

    # Gráficos e sumário base
    save_and_plot(scenarios)
    print_summary_insights(scenarios)
    print_summary_table(scenarios)

    # =========================================================
    # NÍVEL 1: ANÁLISE DE SENSIBILIDADE
    # =========================================================
    if run_sensitivity:
        print("\n[2] ANÁLISE DE SENSIBILIDADE (NÍVEL 1)...\n")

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

        print("\n  ✅ Sensibilidade salva: output/sensitivity_*.csv")

    # =========================================================
    # NÍVEL 2: OTIMIZAÇÃO + CONTRAFACTUAIS
    # =========================================================
    if run_level2:
        print("\n[3] OTIMIZAÇÃO MULTIOBJETIVO + CONTRAFACTUAIS (NÍVEL 2)...\n")

        # --- Otimização ---
        print("\n  3a. Otimização Multiobjetivo\n")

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

        # --- Contrafactuais ---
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

        # --- Métricas adicionais ---
        save_and_plot_level2_metrics({'base': scenarios})

        print("\n" + "="*70)
        print("  ✅ NÍVEL 2 COMPLETO")
        print("="*70)
        print("\n  Arquivos gerados:")
        print("    02_pareto_frontier_3d.png")
        print("    03_optimization_heatmaps.png")
        print("    04_contrafactual_robustness.png")
        print("    06_level2_metrics.png")
        print("    optimization_*.csv / contrafactual_*.csv")

    # =========================================================
    # NÍVEL 3: ESPACIAL + ADAPTATIVA + ROBUSTEZ
    # =========================================================
    if run_level3:
        print("\n[4] CAMADA ESPACIAL + POLÍTICA ADAPTATIVA + ROBUSTEZ (NÍVEL 3)...\n")

        # --- Camada Espacial ---
        print("  4a. Camada Espacial Avançada\n")

        geography = UrbanGeography(n_zones=5, pop_size=10000)

        print(f"     Zonas criadas: {geography.n_zones}")
        print(f"     Centro (Z0):   {geography.population_distribution[0]*100:.0f}%")

        zone_assignment = geography.assign_people_to_zones(1000)
        mobility_result = geography.simulate_mobility(zone_assignment)

        geography.plot_geography()
        print("     ✅ 08_spatial_geography.png")

        # --- Política Adaptativa ---
        print("\n  4b. Política Adaptativa Temporal\n")

        policy_comp = PolicyComparison(n_days=365, pop_size=10000, beta_calibrated=beta_calibrated)
        results_adaptive = policy_comp.compare_all_policies()

        policy_comp.print_comparison_summary(results_adaptive)
        policy_comp.plot_comparison(results_adaptive)
        print("     ✅ 09_adaptive_policy_comparison.png")

        # --- Robustez ---
        print("\n  4c. Análise de Robustez e Justiça\n")

        robustness_tester = RobustnessTest(n_zones=5, pop_size=10000)
        df_robustness = robustness_tester.run_robustness_sweep(
            noise_levels=[0.0, 50, 100, 150, 200]
        )

        robustness_tester.print_robustness_summary(df_robustness)
        robustness_tester.plot_robustness_results(df_robustness)

        df_robustness.to_csv('output/robustness_noise_analysis.csv', index=False)
        print("     ✅ 10_robustness_fairness_analysis.png")

        print("\n" + "="*70)
        print("  ✅ NÍVEL 3 COMPLETO — PIPELINE PUBLICÁVEL")
        print("="*70)
        print("\n  Arquivos gerados:")
        print("    00_serie_historica_real.png  ← Dados reais de São Leopoldo")
        print("    07_calibration_results.png   ← Ajuste β, σ, γ")
        print("    08_spatial_geography.png     ← Mapa urbano + mobilidade")
        print("    09_adaptive_policy_comparison.png")
        print("    10_robustness_fairness_analysis.png")
        print("    robustness_noise_analysis.csv")

    # =========================================================
    # RESUMO FINAL
    # =========================================================
    print("\n" + "="*70)
    print("  SIMULAÇÃO CONCLUÍDA")
    print("="*70)

    if beta_calibrated is not None:
        print(f"\n  Beta usado: {beta_calibrated:.6f} (calibrado — São Leopoldo/RS)")
        print(f"  Fator subnotificação: 7x (aplicado nos dados reais)")
    else:
        print(f"\n  Beta usado: 0.016 (padrão Covasim)")
        print(f"  Para calibração real: python main.py level3")

    print(f"  Rodadas Monte Carlo por política: {N_RUNS}")
    print(f"  Populações simuladas: {10000:,} agentes")
    print(f"  Duração: 365 dias")
    print()


# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":
    # Argumentos:
    #   python main.py              → base
    #   python main.py sensitivity  → base + sensibilidade (Nível 1)
    #   python main.py level2       → base + N1 + otimização + contrafactuais
    #   python main.py level3       → pipeline completo com calibração real

    run_sensitivity = any(
        a in sys.argv for a in ['sensitivity', 'level2', 'level3']
    )
    run_level2 = any(
        a in sys.argv for a in ['level2', 'level3']
    )
    run_level3 = 'level3' in sys.argv

    main(
        run_sensitivity=run_sensitivity,
        run_level2=run_level2,
        run_level3=run_level3
    )