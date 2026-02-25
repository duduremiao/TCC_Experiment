"""
Política Adaptativa Temporal — Nível 3

Política que atualiza dinamicamente o limiar de risco conforme:
- Tendência de infecções (crescente/decrescente)
- Capacidade hospitalar
- Tempo de resposta do sistema
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class AdaptiveDynamicPolicy:
    """
    Política que ajusta limiares em tempo real conforme dinâmica epidemiológica.
    
    Lógica:
    -------
    1. Calcula taxa de mudança de infecções (últimos 7 dias)
    2. Se crescendo rapidamente → reduz limiar (mais quarentenas)
    3. Se controlado/decrescendo → aumenta limiar (menos quarentenas)
    4. Respeita bounds [min_threshold, max_threshold] para evitar oscilação extrema
    
    Compara desempenho contra políticas FIXAS (lockdown, risk_targeted).
    """
    
    def __init__(self, 
                 base_threshold=0.7,
                 min_threshold=0.3,
                 max_threshold=0.9,
                 trend_window=7,
                 update_interval=7,
                 aggressiveness=0.05):
        """
        Inicializa política adaptativa.
        
        Parâmetros:
        -----------
        base_threshold : float
            Limiar inicial
        
        min_threshold : float
            Limiar mínimo (não desce abaixo)
        
        max_threshold : float
            Limiar máximo (não sobe acima)
        
        trend_window : int
            Janela (dias) para calcular tendência
        
        update_interval : int
            A cada quantos dias atualiza o limiar?
        
        aggressiveness : float
            Magnitude da mudança por dia de tendência
        """
        
        self.base_threshold = base_threshold
        self.current_threshold = base_threshold
        self.min_threshold = min_threshold
        self.max_threshold = max_threshold
        self.trend_window = trend_window
        self.update_interval = update_interval
        self.aggressiveness = aggressiveness
        
        # Histórico para rastreamento
        self.history = {
            'day': [],
            'n_infected': [],
            'threshold': [],
            'trend': [],
            'n_quarantined': [],
            'hospital_occupancy': []
        }
    
    def calculate_trend(self, recent_infections):
        """
        Calcula tendência de infecções usando regressão linear.
        
        Retorna inclinação (positiva = crescendo, negativa = decrescendo).
        
        Parâmetros:
        -----------
        recent_infections : array
            Últimos N dias de contagens de infectados
        
        Retorna:
        --------
        float : inclinação (infecções/dia)
        """
        
        if len(recent_infections) < 2:
            return 0.0
        
        x = np.arange(len(recent_infections))
        y = np.array(recent_infections)
        
        # Regressão linear: y = a + bx
        coeffs = np.polyfit(x, y, 1)
        slope = coeffs[0]
        
        return slope
    
    def update_threshold(self, n_infected, day):
        """
        Atualiza limiar conforme tendência epidemiológica.
        
        Lógica:
        -------
        Se tendência > 0 (crescendo):
            - reduz limiar → mais quarentenas → tenta frear
        
        Se tendência < 0 (decrescendo):
            - aumenta limiar → menos quarentenas → economiza recursos
        
        Parâmetros:
        -----------
        n_infected : array
            Histórico de infected (últimos trend_window dias mínimo)
        
        day : int
            Dia atual (para log)
        
        Retorna:
        --------
        float : novo limiar
        bool : atualização ocorreu?
        """
        
        # Só atualiza a cada update_interval dias
        if day % self.update_interval != 0:
            return self.current_threshold, False
        
        # Precisa de pelo menos trend_window dias de histórico
        if len(n_infected) < self.trend_window:
            return self.current_threshold, False
        
        # Calcula tendência dos últimos trend_window dias
        recent = n_infected[-self.trend_window:]
        trend = self.calculate_trend(recent)
        
        # Ajusta limiar
        # Crescendo: reduz limiar (mais restritivo)
        # Decrescendo: aumenta limiar (menos restritivo)
        adjustment = -trend * self.aggressiveness
        
        new_threshold = self.current_threshold + adjustment
        new_threshold = np.clip(new_threshold, self.min_threshold, self.max_threshold)
        
        self.current_threshold = new_threshold
        
        return new_threshold, True, trend
    
    def should_quarantine(self, risk_scores, current_threshold=None):
        """
        Decide quem colocar em quarentena baseado no limiar adaptativo.
        
        Parâmetros:
        -----------
        risk_scores : array
            Vetor de risco [0, 1] para cada pessoa
        
        current_threshold : float, optional
            Se None, usa self.current_threshold
        
        Retorna:
        --------
        array : máscara booleana (True = quarentena)
        """
        
        if current_threshold is None:
            current_threshold = self.current_threshold
        
        return risk_scores >= current_threshold
    
    def step(self, n_infected, risk_scores, hospital_occupancy, day):
        """
        Executa um passo de simulação (1 dia).
        
        Parâmetros:
        -----------
        n_infected : array ou int
            Número de infectados hoje (ou histórico)
        
        risk_scores : array
            Vetor de risco para população
        
        hospital_occupancy : float
            % de ocupação hospitalar [0, 1]
        
        day : int
            Dia da simulação
        
        Retorna:
        --------
        dict : 
            - quarantine_mask: array booleano
            - current_threshold: float
            - threshold_updated: bool
            - trend: float (se atualizado)
        """
        
        # Registra histórico
        if isinstance(n_infected, (list, np.ndarray)):
            n_inf_today = n_infected[-1] if len(n_infected) > 0 else 0
            all_infected = list(n_infected)
        else:
            n_inf_today = n_infected
            all_infected = self.history['n_infected'] + [n_infected]
        
        # Tenta atualizar limiar
        update_result = self.update_threshold(all_infected, day)
        
        if len(update_result) == 3:
            new_threshold, updated, trend = update_result
        else:
            new_threshold, updated = update_result
            trend = 0.0
        
        # Decide quarentenas com novo limiar
        quarantine_mask = self.should_quarantine(risk_scores, new_threshold)
        n_quarantined = quarantine_mask.sum()
        
        # Registra
        self.history['day'].append(day)
        self.history['n_infected'].append(n_inf_today)
        self.history['threshold'].append(new_threshold)
        self.history['trend'].append(trend if updated else 0)
        self.history['n_quarantined'].append(n_quarantined)
        self.history['hospital_occupancy'].append(hospital_occupancy)
        
        return {
            'quarantine_mask': quarantine_mask,
            'current_threshold': new_threshold,
            'threshold_updated': updated,
            'trend': trend if updated else None,
            'n_quarantined': n_quarantined
        }
    
    def get_history_df(self):
        """
        Retorna histórico como DataFrame.
        """
        return pd.DataFrame(self.history)
    
    def reset_history(self):
        """
        Limpa histórico (novo run).
        """
        self.history = {
            'day': [],
            'n_infected': [],
            'threshold': [],
            'trend': [],
            'n_quarantined': [],
            'hospital_occupancy': []
        }


class PolicyComparison:
    """
    Compara desempenho: Política Adaptativa vs Fixas (Lockdown, Risk_Targeted).
    """
    
    def __init__(self, n_days=365, pop_size=10000):
        """
        Inicializa comparação de políticas.
        """
        self.n_days = n_days
        self.pop_size = pop_size
        
        self.adaptive_policy = AdaptiveDynamicPolicy(
            base_threshold=0.7,
            min_threshold=0.3,
            max_threshold=0.9,
            trend_window=7,
            update_interval=7,
            aggressiveness=0.05
        )
    
    def simulate_infections_trajectory(self, policy_type='adaptive'):
        """
        Simula trajetória de infecções com dinâmica epidemiológica realista.
        
        Beta com variação temporal (sazonalidade simulada).
        """
        
        n_infected = np.zeros(self.n_days)
        n_infected[0] = 10  # Seed inicial
        
        risk_scores = np.random.uniform(0, 1, self.pop_size)
        
        beta_base = 0.016
        gamma = 1/10
        
        results = {
            'day': [],
            'n_infected': [],
            'n_quarantined': [],
            'hospital_occupancy': [],
            'threshold': [],
            'policy_type': policy_type
        }
        
        for day in range(1, self.n_days):
            # Dinamicidade: beta muda com sazonalidade (menor no verão)
            seasonality = 0.8 + 0.4 * np.sin(2 * np.pi * day / 365)
            beta = beta_base * seasonality
            
            # Risco score muda a cada dia (mobilidade, variância)
            risk_scores = np.clip(risk_scores + np.random.normal(0, 0.1, self.pop_size), 0, 1)
            
            # Determina quarentenas conforme política
            if policy_type == 'adaptive':
                step_result = self.adaptive_policy.step(
                    n_infected[:day],
                    risk_scores,
                    n_infected[day-1] / self.pop_size * 0.1,  # Hospital occupancy
                    day
                )
                quarantine_mask = step_result['quarantine_mask']
                threshold = step_result['current_threshold']
            
            elif policy_type == 'lockdown':
                # Lockdown: sempre quarentena >50% (fixo)
                quarantine_mask = risk_scores >= 0.5
                threshold = 0.5
            
            elif policy_type == 'risk_targeted':
                # Risk-targeted: quarentena >70% (fixo)
                quarantine_mask = risk_scores >= 0.7
                threshold = 0.7
            
            else:
                raise ValueError(f"Policy unknown: {policy_type}")
            
            # Efeito proporcional da quarentena: mais pessoas isoladas => menor transmissão
            quarantine_share = quarantine_mask.sum() / self.pop_size
            quarantine_effect = np.clip(1.0 - 0.8 * quarantine_share, 0.2, 1.0)
            beta_effective = beta * quarantine_effect
            
            # SEIR - infecção
            contacts = beta_effective * n_infected[day-1] * (1 - n_infected[day-1] / self.pop_size)
            new_infected = max(0, n_infected[day-1] + contacts - gamma * n_infected[day-1])
            
            n_infected[day] = min(new_infected, self.pop_size)
            
            # Log
            results['day'].append(day)
            results['n_infected'].append(n_infected[day])
            results['n_quarantined'].append(quarantine_mask.sum())
            results['hospital_occupancy'].append(n_infected[day] / self.pop_size * 0.1)
            results['threshold'].append(threshold)
        
        return pd.DataFrame(results)
    
    def compare_all_policies(self):
        """
        Executa simulação para 3 políticas e retorna comparação.
        """
        
        results = {}
        
        for policy in ['adaptive', 'lockdown', 'risk_targeted']:
            print(f"   Simulando política: {policy}...")
            self.adaptive_policy.reset_history()
            results[policy] = self.simulate_infections_trajectory(policy)
        
        return results
    
    def plot_comparison(self, results, output_dir='output'):
        """
        Plota comparação de 3 políticas.
        """
        
        import os
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        fig.suptitle('Política Adaptativa vs Políticas Fixas — Nível 3', 
                     fontsize=14, fontweight='bold')
        
        colors = {'adaptive': 'green', 'lockdown': 'red', 'risk_targeted': 'orange'}
        
        # Plot 1: Trajetória de infecções
        ax = axes[0, 0]
        for policy, df in results.items():
            ax.plot(df['day'], df['n_infected'], label=policy.capitalize(), 
                   color=colors[policy], linewidth=2, marker='o', markersize=2, alpha=0.7)
        ax.set_xlabel('Dia', fontweight='bold')
        ax.set_ylabel('Infectados', fontweight='bold')
        ax.set_title('1. Trajetória de Infecções', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 2: Pessoas em quarentena
        ax = axes[0, 1]
        for policy, df in results.items():
            ax.plot(df['day'], df['n_quarantined'], label=policy.capitalize(), 
                   color=colors[policy], linewidth=2, marker='o', markersize=2, alpha=0.7)
        ax.set_xlabel('Dia', fontweight='bold')
        ax.set_ylabel('Pessoas em Quarentena', fontweight='bold')
        ax.set_title('2. Pessoas em Quarentena', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 3: Limiar adaptativo (só adaptive)
        ax = axes[1, 0]
        df_adaptive = results['adaptive']
        ax.plot(df_adaptive['day'], df_adaptive['threshold'], 
               color=colors['adaptive'], linewidth=2, label='Threshold Adaptativo')
        ax.axhline(0.5, color=colors['lockdown'], linestyle='--', linewidth=2, label='Lockdown (0.5)')
        ax.axhline(0.7, color=colors['risk_targeted'], linestyle='--', linewidth=2, label='Risk (0.7)')
        ax.set_xlabel('Dia', fontweight='bold')
        ax.set_ylabel('Limiar', fontweight='bold')
        ax.set_title('3. Evolução do Limiar Adaptativo', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0.2, 1.0)
        
        # Plot 4: Ocupação hospitalar
        ax = axes[1, 1]
        for policy, df in results.items():
            ax.plot(df['day'], df['hospital_occupancy'], label=policy.capitalize(), 
                   color=colors[policy], linewidth=2, marker='o', markersize=2, alpha=0.7)
        ax.set_xlabel('Dia', fontweight='bold')
        ax.set_ylabel('Ocupação Hospitalar (%)', fontweight='bold')
        ax.set_title('4. Ocupação Hospitalar', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/09_adaptive_policy_comparison.png', dpi=300, bbox_inches='tight')
        print(f"\n✅ Comparação de políticas salva: {output_dir}/09_adaptive_policy_comparison.png")
        plt.close()
    
    def print_comparison_summary(self, results):
        """
        Imprime resumo comparativo de políticas.
        """
        
        print("\n" + "="*70)
        print("RESUMO COMPARATIVO: POLÍTICA ADAPTATIVA vs POLÍTICAS FIXAS")
        print("="*70)
        
        metrics = {}
        
        for policy, df in results.items():
            peak_infections = df['n_infected'].max()
            total_infections = df['n_infected'].sum()
            avg_quarantined = df['n_quarantined'].mean()
            peak_hospital = df['hospital_occupancy'].max()
            
            metrics[policy] = {
                'peak_infections': peak_infections,
                'total_infections': total_infections,
                'avg_quarantined': avg_quarantined,
                'peak_hospital': peak_hospital
            }
            
            print(f"\n{policy.upper():.<30}")
            print(f"  Pico de infecções:      {peak_infections:>8.0f}")
            print(f"  Infecções totais (AUC): {total_infections:>8.0f}")
            print(f"  Média em quarentena:    {avg_quarantined:>8.0f}")
            print(f"  Pico ocupação hospital: {peak_hospital:>8.1%}")
        
        print("\n" + "="*70)
        
        # Calcula ganho da adaptativa vs fixas
        adaptive_peak = metrics['adaptive']['peak_infections']
        lockdown_peak = metrics['lockdown']['peak_infections']
        risk_peak = metrics['risk_targeted']['peak_infections']
        
        print(f"\nGANHO RELATIVO (ADAPTATIVA):")
        print(f"  vs Lockdown:      {(1 - adaptive_peak/lockdown_peak)*100:>6.1f}% menos pico")
        print(f"  vs Risk-Targeted: {(1 - adaptive_peak/risk_peak)*100:>6.1f}% menos pico")


if __name__ == '__main__':
    print("\n🧪 TESTE: Adaptive Policy Module\n")
    
    comp = PolicyComparison(n_days=365, pop_size=10000)
    
    print("🔄 Simulando 3 políticas...")
    results = comp.compare_all_policies()
    
    comp.print_comparison_summary(results)
    comp.plot_comparison(results)
    
    print("\n✅ Teste completo!")
