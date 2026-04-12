"""
Critérios de Decisão e Filtragem Multiobjetivo — Nível 1

Define:
1. Função-objetivo ponderada
2. Filtro Pareto (soluções não-dominadas)
3. Métricas de comparação entre políticas
"""

import numpy as np
import pandas as pd


def objective_function(infections, pdr, mobility,
                      w_infections=0.4, w_pdr=0.35, w_mobility=0.25):
    """
    Função-objetivo para decisão de política.
    
    Objetivo: MINIMIZAR score_total
    
    Parâmetros:
    -----------
    infections : float
        Total de infecções (maior = pior)
    
    pdr : float
        Person-Days under Restriction (maior = pior)
    
    mobility : float
        Mobilidade acumulada (maior = melhor, então negativo no score)
    
    w_* : float
        Pesos (devem somar 1.0)
        - w_infections: importância do controle sanitário
        - w_pdr: importância do custo social
        - w_mobility: importância da qualidade de vida
    
    Retorna:
    --------
    float : score total (minimizar é ótimo)
    
    Exemplo:
    --------
    >>> obj = objective_function(infections=5000, pdr=100000, mobility=200000)
    >>> print(f"Score: {obj:.3f}")
    """
    
    # Normaliza cada métrica [0, 1]
    # Assumindo valores típicos:
    # - infections: 0 a 10000
    # - pdr: 0 a 5000000 (365 dias × 10000 pessoas em pior caso)
    # - mobility: 0 a 3650 (365 dias × 1.0 de mobilidade máxima)
    
    inf_norm = min(infections / 10000.0, 1.0)
    pdr_norm = min(pdr / 5000000.0, 1.0)
    mob_norm = 1.0 - min(mobility / 3650.0, 1.0)  # Maior mobilidade é melhor
    
    score = (w_infections * inf_norm + 
             w_pdr * pdr_norm + 
             w_mobility * mob_norm)
    
    return score


def compare_policies(scenarios):
    """
    Compara políticas baseado em múltiplas métricas.
    
    Parâmetros:
    -----------
    scenarios : list of dict
        Resultados de run_monte_carlo() para cada política
    
    Retorna:
    --------
    DataFrame com comparação normalizada
    """
    
    data = []
    
    for sc in scenarios:
        data.append({
            'Política': sc['label'],
            'Infecções': int(sc['mean_inf_total']),
            'PDR': int(sc['mean_pdr_total']),
            'Mobilidade': int(sc['mean_mobility_total']),
            'Dados Cloud (MB)': sc['mean_data_cloud'] / (1024 * 1024),
            'Dados Edge (MB)': sc['mean_data_edge'] / (1024 * 1024),
        })
    
    df = pd.DataFrame(data)
    return df


def pareto_filter(values_dict, objectives):
    """
    Filtra soluções não-dominadas de Pareto (multi-objetivo).
    
    A solução A domina B se:
    - A é melhor em TODOS os objetivos (ou igual em todos, melhor em algum)
    
    Parâmetros:
    -----------
    values_dict : dict
        {'solução_id': {'objetivo1': valor1, 'objetivo2': valor2, ...}}
        Exemplo:
        {
            'Lockdown': {'infecções': 3000, 'pdr': 500000, 'mobilidade': 100},
            'Gêmeo Digital': {'infecções': 4500, 'pdr': 200000, 'mobilidade': 250}
        }
    
    objectives : dict
        {'objetivo1': 'minimize', 'objetivo2': 'maximize'}
        Define se cada objetivo deve ser minimizado ou maximizado
    
    Retorna:
    --------
    list : IDs das soluções Pareto-ótimas (não-dominadas)
    
    Exemplo:
    --------
    >>> solutions = {
    ...     'Sol1': {'obj1': 10, 'obj2': 100},
    ...     'Sol2': {'obj1': 5, 'obj2': 150},
    ...     'Sol3': {'obj1': 7, 'obj2': 120},
    ... }
    >>> objectives = {'obj1': 'minimize', 'obj2': 'minimize'}
    >>> pareto = pareto_filter(solutions, objectives)
    >>> print(pareto)  # Retorna soluções não-dominadas
    """
    
    IDs = list(values_dict.keys())
    pareto_set = []
    
    for id_A in IDs:
        is_dominated = False
        
        for id_B in IDs:
            if id_A == id_B:
                continue
            
            # Verifica se B domina A
            dominates = True
            for obj_name, direction in objectives.items():
                val_A = values_dict[id_A][obj_name]
                val_B = values_dict[id_B][obj_name]
                
                if direction == 'minimize':
                    if val_A < val_B:  # A é melhor que B neste objetivo
                        dominates = False
                        break
                else:  # maximize
                    if val_A > val_B:  # A é melhor que B neste objetivo
                        dominates = False
                        break
            
            if dominates:
                is_dominated = True
                break
        
        if not is_dominated:
            pareto_set.append(id_A)
    
    return pareto_set


def print_decision_summary(scenarios):
    """
    Imprime resumo de decisão com recomendações.
    
    Parâmetros:
    -----------
    scenarios : list of dict
        Resultados de run_monte_carlo()
    """
    
    print("\n" + "="*120)
    print("🎯 CRITÉRIO DE DECISÃO — RESUMO EXECUTIVO")
    print("="*120)
    
    if len(scenarios) < 3:
        print("❌ Requer mínimo 3 cenários para análise")
        return
    
    # Extrai dados
    baseline = scenarios[0]  # Sem controle
    lockdown = scenarios[1]  # Lockdown
    gemeo = scenarios[2]     # Gêmeo Digital
    
    baseline_inf = baseline['mean_inf_total']
    lockdown_inf = lockdown['mean_inf_total']
    gemeo_inf = gemeo['mean_inf_total']
    
    baseline_pdr = baseline['mean_pdr_total']
    lockdown_pdr = lockdown['mean_pdr_total']
    gemeo_pdr = gemeo['mean_pdr_total']
    
    baseline_mob = baseline['mean_mobility_total']
    lockdown_mob = lockdown['mean_mobility_total']
    gemeo_mob = gemeo['mean_mobility_total']
    
    # Tabela comparativa normalizada
    print("\n📊 TABELA COMPARATIVA (Normalizada: Baseline = 100%)")
    
    data = {
        'Métrica': ['Infecções', 'PDR (Custo Social)', 'Mobilidade (QV)'],
        'Baseline': ['100%', '100%', '100%'],
        'Lockdown': [
            f"{(lockdown_inf/baseline_inf)*100:.0f}%",
            f"{(lockdown_pdr/baseline_pdr)*100:.0f}%" if baseline_pdr > 0 else f"{lockdown_pdr:.0f}",
            f"{(lockdown_mob/baseline_mob)*100:.0f}%" if baseline_mob > 0 else f"{lockdown_mob:.0f}"
        ],
        'Gêmeo Digital': [
            f"{(gemeo_inf/baseline_inf)*100:.0f}%",
            f"{(gemeo_pdr/baseline_pdr)*100:.0f}%" if baseline_pdr > 0 else f"{gemeo_pdr:.0f}",
            f"{(gemeo_mob/baseline_mob)*100:.0f}%" if baseline_mob > 0 else f"{gemeo_mob:.0f}"
        ]
    }
    
    df_comp = pd.DataFrame(data)
    print(df_comp.to_string(index=False))
    
    # Análise Pareto
    print("\n\n🔷 ANÁLISE PARETO — Quais políticas são não-dominadas?")
    
    values = {
        'Sem Controle': {
            'infecções': baseline_inf,
            'pdr': baseline_pdr,
            'mobilidade': baseline_mob
        },
        'Lockdown': {
            'infecções': lockdown_inf,
            'pdr': lockdown_pdr,
            'mobilidade': lockdown_mob
        },
        'Gêmeo Digital': {
            'infecções': gemeo_inf,
            'pdr': gemeo_pdr,
            'mobilidade': gemeo_mob
        }
    }
    
    objectives = {
        'infecções': 'minimize',
        'pdr': 'minimize',
        'mobilidade': 'maximize'  # Queremos MAIOR mobilidade
    }
    
    pareto_solutions = pareto_filter(values, objectives)
    
    print(f"\n   Soluções Pareto-ótimas: {pareto_solutions}")
    
    if 'Gêmeo Digital' in pareto_solutions:
        print("   ✅ Gêmeo Digital é não-dominada!")
    else:
        print("   ⚠️ Gêmeo Digital é dominada por outra solução")
    
    # Função-objetivo
    print("\n\n📈 AVALIAÇÃO POR FUNÇÃO-OBJETIVO PONDERADA")
    print("   Pesos padrão: Infecções=40%, PDR=35%, Mobilidade=25%")
    
    score_baseline = objective_function(baseline_inf, baseline_pdr, baseline_mob)
    score_lockdown = objective_function(lockdown_inf, lockdown_pdr, lockdown_mob)
    score_gemeo = objective_function(gemeo_inf, gemeo_pdr, gemeo_mob)
    
    print(f"\n   Sem Controle:    {score_baseline:.3f}")
    print(f"   Lockdown:        {score_lockdown:.3f}")
    print(f"   Gêmeo Digital:   {score_gemeo:.3f}")
    
    scores = [
        ('Sem Controle', score_baseline),
        ('Lockdown', score_lockdown),
        ('Gêmeo Digital', score_gemeo)
    ]
    scores.sort(key=lambda x: x[1])
    
    print(f"\n   🏆 RANKING:")
    for rank, (name, score) in enumerate(scores, 1):
        print(f"       {rank}. {name} (score={score:.3f})")
    
    # Recomendação final
    print("\n\n✨ RECOMENDAÇÃO FINAL")
    
    if 'Gêmeo Digital' in pareto_solutions and score_gemeo <= scores[1][1]:
        pct_pdr_savings = ((lockdown_pdr - gemeo_pdr) / lockdown_pdr * 100) if lockdown_pdr > 0 else 0
        pct_inf_diff = ((gemeo_inf - lockdown_inf) / lockdown_inf * 100) if lockdown_inf > 0 else 0
        
        print(f"\n   🟢 GÊMEO DIGITAL é RECOMENDADO (análise Pareto multicriterial):")
        print(f"      • Economia de {pct_pdr_savings:.0f}% em custo social (PDR)")
        print(f"      • Variação de {pct_inf_diff:+.0f}% em infecções vs Lockdown")

        if abs(pct_inf_diff) < pct_pdr_savings:
            print(f"\n      ✅ H1 CONFIRMADA: |Δinfecções| ({abs(pct_inf_diff):.0f}%) < ganho PDR ({pct_pdr_savings:.0f}%) — trade-off favorável.")
        else:
            print(f"\n      ℹ️  NOTA H1: |Δinfecções| ({abs(pct_inf_diff):.0f}%) > ganho PDR ({pct_pdr_savings:.0f}%) pelo critério simples.")
            print(f"           Recomendação mantida pelo score Pareto ponderado (infecções × PDR × mobilidade).")
            print(f"           Este é o trade-off esperado da quarentena seletiva — ver análise Pareto acima.")
    
    else:
        print(f"\n   ❌ Gêmeo Digital não é competitivo nesta configuração.")
        print(f"      Revisar: risk_threshold, capacity_limit ou métricas de risco.")
    
    print("\n" + "="*120 + "\n")


if __name__ == '__main__':
    # Teste de Pareto
    print("\n🧪 TESTE: Pareto Filter\n")
    
    test_solutions = {
        'A': {'obj1': 5, 'obj2': 10},   # Pareto
        'B': {'obj1': 3, 'obj2': 8},    # Domina A (melhor em obj1, pior em obj2)
        'C': {'obj1': 6, 'obj2': 7},    # Domina A (melhor em obj2, pior em obj1)
        'D': {'obj1': 8, 'obj2': 15},   # Dominada por todos
    }
    
    test_objectives = {'obj1': 'minimize', 'obj2': 'minimize'}
    
    pareto = pareto_filter(test_solutions, test_objectives)
    print(f"Soluções Pareto-ótimas: {pareto}\n")
