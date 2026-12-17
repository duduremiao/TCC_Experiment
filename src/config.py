# Parâmetros da Simulação
SEED = 42
POP_SIZE = 10000     # Aumente para 10k ou 50k na versão final se tiver RAM
DURATION = 365       # Dias

# PARÂMETROS DE MOBILIDADE
BASELINE_MOBILITY = 1.0  # Mobilidade normal (sem restrições)
MOBILITY_ISOLATION = 0.05  # Mobilidade durante isolamento (5% da normal)
MOBILITY_REGIONAL_RESTRICTION = 0.6  # Mobilidade com restrição regional (60% da normal)

# ===== CONFIGURAÇÃO PADRÃO DO EXPERIMENTO TCC — NÍVEL 1 =====
EXPERIMENT_CONFIG = {
    'name': 'TCC_Baseline_v1',
    'description': 'Experimento base para TCC: comparação de 3 políticas',
    'population_size': POP_SIZE,
    'duration_days': DURATION,
    'monte_carlo_runs': 5,  # Para testes; usar 20-50 para TCC final
    'seed_base': SEED,
    
    'scenarios': [
        {
            'policy': 'no_action',
            'label': 'Sem Controle',
            'description': 'Baseline: sem intervenção (SEIR natural)'
        },
        {
            'policy': 'lockdown_global',
            'label': 'Lockdown Reativo',
            'description': 'Policy clássica: lockdown global quando sintomático > threshold'
        },
        {
            'policy': 'risk_targeted',
            'label': 'Gêmeo Digital (Proposto)',
            'description': 'Policy proposta: quarentena direcionada por risco (temp + geo)'
        }
    ]
}

# ===== GRIDS DE SENSIBILIDADE PARA NÍVEL 1 =====
# Análise: variar risk_threshold e capacity_limit
# Salva resultados em output/sensitivity_results.csv

RISK_THRESHOLDS_GRID = [0.5, 0.6, 0.7, 0.8, 0.9]
"""
Limiar de risco para quarentena na política risk_targeted.
Valores baixos (0.5) = quarentena mais agressiva
Valores altos (0.9) = quarentena mais restrita
"""

CAPACITY_LIMITS_GRID = [0.005, 0.01, 0.02, 0.05]
"""
Limiar de capacidade para lockdown_global.
Quando symptomatic% > capacity_limit, ativa lockdown global.
Exemplo: 0.01 = 1% de sintomáticos triggereia lockdown
"""

# ===== PARÂMETROS PADRÃO DE RISCO =====
DEFAULT_RISK_THRESHOLD = 0.7  # Valor padrão para policy risk_targeted
DEFAULT_CAPACITY_LIMIT = 0.01  # Valor padrão para policy lockdown_global

# ===== CORREÇÕES DO MODELO (versão para publicação) =====
QUARANTINE_DAYS = 14          # Duração da quarentena individual (renovada enquanto risco > limiar)
HOTSPOT_THRESHOLD = 0.02      # Zona vira hotspot se > 2% dos agentes estiverem em alto risco
HOSPITALIZATION_RATE = 0.05   # 5% dos infectados ativos demandam leito
HOSPITAL_CAPACITY_RATE = 0.005  # 5 leitos por 1.000 habitantes
BETA_HIGH = 0.038665          # Cenário de alta transmissão (não é calibrado; ver README)
