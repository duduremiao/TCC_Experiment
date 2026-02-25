import numpy as np
from src.simulation import run_monte_carlo
from src.analysis import save_and_plot, print_summary_insights, print_summary_table, save_and_plot_level2_metrics
from src.sensitivity_analysis import run_sensitivity_analysis, plot_sensitivity_results, print_sensitivity_summary
from src.optimization import run_parameter_sweep, plot_pareto_frontier_3d, plot_optimization_heatmaps, identify_pareto_optimal, print_optimization_summary
from src.contrafactual_scenarios import run_all_contrafactual_scenarios, plot_contrafactual_comparison, print_contrafactual_summary
from src.calibration import EpidemiologicalCalibration
from src.spatial_layer import UrbanGeography
from src.adaptive_policy import PolicyComparison
from src.robustness_analysis import RobustnessTest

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
        Se True, executa calibração + spatial layer + adaptive policy + robustness (Nível 3).
    """
    
    print("=== INICIANDO SIMULAÇÃO MONTE CARLO (TCC) ===\n")
    
    # N_RUNS = Quantas vezes simular cada cenário para tirar a média
    # 5 é rápido para testar, 20 é ideal para o TCC final.
    N_RUNS = 5 
    
    scenarios = []
    
    # ===== CENÁRIOS BASE =====
    print("\n📊 EXECUTANDO CENÁRIOS BASE...\n")
    scenarios.append(run_monte_carlo('no_action', 'Sem Controle', n_runs=N_RUNS))
    scenarios.append(run_monte_carlo('lockdown_global', 'Lockdown Reativo', n_runs=N_RUNS))
    scenarios.append(run_monte_carlo('risk_targeted', 'Gêmeo Digital (Proposto)', n_runs=N_RUNS))
    
    # Gera resultados básicos
    save_and_plot(scenarios)
    print_summary_insights(scenarios)
    print_summary_table(scenarios)
    
    # ===== NÍVEL 1: ANÁLISE DE SENSIBILIDADE =====
    if run_sensitivity:
        print("\n\n📈 EXECUTANDO ANÁLISE DE SENSIBILIDADE (NÍVEL 1)...\n")
        
        df_lockdown = run_sensitivity_analysis('lockdown_global', 'Lockdown Reativo', n_runs=N_RUNS)
        df_risk = run_sensitivity_analysis('risk_targeted', 'Gêmeo Digital', n_runs=N_RUNS)
        
        # Salvar em CSV
        df_lockdown.to_csv('output/sensitivity_lockdown.csv', index=False)
        df_risk.to_csv('output/sensitivity_risk_targeted.csv', index=False)
        
        print("\n✅ Resultados de sensibilidade salvos em output/sensitivity_*.csv")
        
        # Plotar
        plot_sensitivity_results(df_lockdown, df_risk)
        print_sensitivity_summary(df_lockdown, df_risk)
    
    # ===== NÍVEL 2: OTIMIZAÇÃO MULTIOBJETIVO + CONTRAFACTUAIS =====
    if run_level2:
        print("\n\n🚀 EXECUTANDO NÍVEL 2: OTIMIZAÇÃO + CONTRAFACTUAIS...\n")
        
        # --- PARTE 1: Otimização Multiobjetivo ---
        print("\n📈 1. OTIMIZAÇÃO MULTIOBJETIVO\n")
        
        df_opt_lockdown = run_parameter_sweep('lockdown_global', 'Lockdown Reativo', n_runs=N_RUNS)
        df_opt_risk = run_parameter_sweep('risk_targeted', 'Gêmeo Digital', n_runs=N_RUNS)
        
        # Salvar em CSV
        df_opt_lockdown.to_csv('output/optimization_lockdown.csv', index=False)
        df_opt_risk.to_csv('output/optimization_risk_targeted.csv', index=False)
        
        print("\n✅ Resultados de otimização salvos em output/optimization_*.csv")
        
        # Plotar fronteira Pareto 3D
        plot_pareto_frontier_3d(df_opt_lockdown, df_opt_risk)
        
        # Plotar heatmaps de otimização
        plot_optimization_heatmaps(df_opt_lockdown, df_opt_risk)
        
        # Identificar pontos ótimos
        results_opt = identify_pareto_optimal(df_opt_lockdown, df_opt_risk)
        print_optimization_summary(results_opt)
        
        # --- PARTE 2: Cenários Contrafactuais ---
        print("\n🔬 2. ANÁLISE DE ROBUSTEZ — CENÁRIOS CONTRAFACTUAIS\n")
        
        policy_scenarios = {
            'no_action': 'Sem Controle',
            'lockdown_global': 'Lockdown Reativo',
            'risk_targeted': 'Gêmeo Digital'
        }
        
        results_contrafactual = run_all_contrafactual_scenarios(policy_scenarios, n_runs=N_RUNS)
        
        # Salvar resultados
        for scenario_key, df in results_contrafactual.items():
            df.to_csv(f'output/contrafactual_{scenario_key}.csv', index=False)
        
        print("\n✅ Resultados de contrafactuais salvos em output/contrafactual_*.csv")
        
        # Plotar comparação
        plot_contrafactual_comparison(results_contrafactual)
        print_contrafactual_summary(results_contrafactual)
        
        # --- PARTE 3: Gráficos Level 2 Adicionais ---
        print("\n📊 3. MÉTRICAS ADICIONAIS (NÍVEL 2)\n")
        
        scenarios_by_mode = {'base': scenarios}
        save_and_plot_level2_metrics(scenarios_by_mode)
        
        print("\n" + "="*100)
        print("✅ NÍVEL 2 COMPLETO!")
        print("="*100)
        print("\nArquivos gerados:")
        print("  • 02_pareto_frontier_3d.png — Fronteira de Pareto 3D")
        print("  • 03_optimization_heatmaps.png — Análise de sensibilidade estendida")
        print("  • 04_contrafactual_robustness.png — Robustez contra adversidades")
        print("  • 06_level2_metrics.png — Métricas hospitalares e estabilidade")
        print("  • optimization_*.csv — Resultados da otimização")
        print("  • contrafactual_*.csv — Resultados dos contrafactuais")
        print("="*100 + "\n")
    
    # ===== NÍVEL 3: CALIBRAÇÃO + CAMADA ESPACIAL + POLÍTICA ADAPTATIVA + ROBUSTEZ =====
    if run_level3:
        print("\n\n🔬 EXECUTANDO NÍVEL 3: CALIBRAÇÃO + ESPACIAL + ADAPTATIVA + ROBUSTEZ...\n")
        
        # --- PARTE 1: Calibração Epidemiológica ---
        print("\n🔧 1. CALIBRAÇÃO EPIDEMIOLÓGICA\n")
        
        try:
            # Tenta carregar dados reais (se houver)
            calibrator = EpidemiologicalCalibration(
                real_data_csv=None,  # Usar dados sintéticos
                train_end_day=250,
                test_start_day=251
            )
        except:
            # Fallback: dados sintéticos
            calibrator = EpidemiologicalCalibration(
                real_data_csv=None,
                train_end_day=250,
                test_start_day=251
            )
        
        print("   Otimizando parâmetros epidemiológicos β, σ, γ...")
        calibrator.calibrate(
            # objective_function espera durações (dias) para latência e infecção
            initial_params=[0.016, 5.1, 10.0],
            method='Nelder-Mead'
        )
        
        validation_metrics = calibrator.validate_on_holdout()
        print(f"   Validação em período holdout (dias 251-365): MAE={validation_metrics.get('mae', 0):.3f}")
        
        calibrator.plot_calibration_results()
        print("   ✅ Calibração completa (07_calibration_results.png)")
        
        # --- PARTE 2: Camada Espacial ---
        print("\n🗺️  2. CAMADA ESPACIAL AVANÇADA\n")
        
        geography = UrbanGeography(n_zones=5, pop_size=10000)
        
        print("   Criando mapa urbano realista com 5 zonas...")
        print(f"   Centro: {geography.population_distribution[0]*100:.0f}%")
        print(f"   Áreas médias: {sum(geography.population_distribution[1:-1])*100:.0f}%")
        print(f"   Periféricos: {geography.population_distribution[-1]*100:.0f}%")
        
        # Simula mobilidade
        zone_assignment = geography.assign_people_to_zones(1000)
        print(f"   Simulando mobilidade inter-zonal a cada dia...")
        
        mobility_result = geography.simulate_mobility(zone_assignment)
        print(f"   Distribuição após 1 dia: {dict(zip(*np.unique(mobility_result, return_counts=True)))}")
        
        geography.plot_geography()
        print("   ✅ Geografia espacial completa (08_spatial_geography.png)")
        
        # --- PARTE 3: Política Adaptativa ---
        print("\n⚙️  3. POLÍTICA ADAPTATIVA TEMPORAL\n")
        
        policy_comp = PolicyComparison(n_days=365, pop_size=10000)
        
        print("   Comparando 3 políticas:")
        print("     • Política Adaptativa (ajusta limiar conforme tendência)")
        print("     • Lockdown (limiar fixo = 0.5)")
        print("     • Risk-Targeted (limiar fixo = 0.7)")
        
        results_policies = policy_comp.compare_all_policies()
        
        policy_comp.print_comparison_summary(results_policies)
        policy_comp.plot_comparison(results_policies)
        print("   ✅ Política adaptativa completa (09_adaptive_policy_comparison.png)")
        
        # --- PARTE 4: Análise de Robustez ---
        print("\n🛡️  4. ANÁLISE DE ROBUSTEZ E JUSTIÇA\n")
        
        robustness_tester = RobustnessTest(n_zones=5, pop_size=10000)
        
        print("   Testando desempenho sob ruído de sensores (GPS):")
        print("     • Níveis: 0m, 50m, 100m, 150m, 200m")
        
        df_robustness = robustness_tester.run_robustness_sweep(
            noise_levels=[0.0, 50, 100, 150, 200]
        )
        
        robustness_tester.print_robustness_summary(df_robustness)
        robustness_tester.plot_robustness_results(df_robustness)
        print("   ✅ Análise de robustez completa (10_robustness_fairness_analysis.png)")
        
        # Salva resultados em CSV
        df_robustness.to_csv('output/robustness_noise_analysis.csv', index=False)
        
        print("\n" + "="*100)
        print("✅ NÍVEL 3 COMPLETO — VERSÃO PUBLICÁVEL!")
        print("="*100)
        print("\nMódulos implementados:")
        print("  1. Calibração epidemiológica com dados reais/sintéticos")
        print("  2. Camada espacial com mobilidade realista")
        print("  3. Política adaptativa temporal")
        print("  4. Análise de robustez e justiça distribucional")
        print("\nArquivos gerados:")
        print("  • 07_calibration_results.png — Ajuste de parâmetros β, σ, γ")
        print("  • 08_spatial_geography.png — Mapa urbano + matriz de mobilidade")
        print("  • 09_adaptive_policy_comparison.png — Comparação de 3 políticas")
        print("  • 10_robustness_fairness_analysis.png — Ruído de sensores + equidade")
        print("  • robustness_noise_analysis.csv — Resultados de robustez")
        print("="*100 + "\n")

if __name__ == "__main__":
    import sys
    
    # Argumentos: python main.py
    #                      sensitivity  → Nível 1
    #                      level2       → Nível 2 (inclui Nível 1)
    #                      level3       → Nível 3 (inclui Nível 1 + 2)
    
    run_sensitivity = 'sensitivity' in sys.argv or 'level2' in sys.argv or 'level3' in sys.argv
    run_level2 = 'level2' in sys.argv or 'level3' in sys.argv
    run_level3 = 'level3' in sys.argv
    
    main(run_sensitivity=run_sensitivity, run_level2=run_level2, run_level3=run_level3)
