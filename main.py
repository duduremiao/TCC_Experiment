from src.simulation import run_monte_carlo
from src.analysis import save_and_plot

def main():
    print("=== INICIANDO SIMULAÇÃO MONTE CARLO (TCC) ===\n")
    
    # N_RUNS = Quantas vezes simular cada cenário para tirar a média
    # 5 é rápido para testar, 20 é ideal para o TCC final.
    N_RUNS = 5 
    
    scenarios = []
    
    # 1. Baseline
    scenarios.append(run_monte_carlo('no_action', 'Sem Controle', n_runs=N_RUNS))
    
    # 2. Tradicional
    scenarios.append(run_monte_carlo('lockdown_global', 'Lockdown Reativo', n_runs=N_RUNS))
    
    # 3. Proposta
    scenarios.append(run_monte_carlo('risk_targeted', 'Gêmeo Digital (Proposto)', n_runs=N_RUNS))
    
    # Gera resultados
    save_and_plot(scenarios)

if __name__ == "__main__":
    main()