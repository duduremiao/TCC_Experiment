"""
Política Adaptativa Temporal — Nível 3

Política que atualiza dinamicamente o limiar de risco conforme:
- Tendência de infecções (crescente/decrescente)
- Capacidade hospitalar
- Tempo de resposta do sistema

CORREÇÃO: PolicyComparison agora aceita beta_calibrated para usar
o mesmo beta das simulações principais (Covasim), tornando os
resultados comparáveis com o Bloco 1 (otimização).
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
    4. Respeita bounds [min_threshold, max_threshold]
    """
    
    def __init__(self, 
                 base_threshold=0.7,
                 min_threshold=0.3,
                 max_threshold=0.9,
                 trend_window=7,
                 update_interval=7,
                 aggressiveness=0.05):
        
        self.base_threshold = base_threshold
        self.current_threshold = base_threshold
        self.min_threshold = min_threshold
        self.max_threshold = max_threshold
        self.trend_window = trend_window
        self.update_interval = update_interval
        self.aggressiveness = aggressiveness
        
        self.history = {
            'day': [],
            'n_infected': [],
            'threshold': [],
            'trend': [],
            'n_quarantined': [],
            'hospital_occupancy': []
        }
    
    def reset_history(self):
        """Reinicia histórico entre simulações de políticas."""
        self.current_threshold = self.base_threshold
        self.history = {
            'day': [],
            'n_infected': [],
            'threshold': [],
            'trend': [],
            'n_quarantined': [],
            'hospital_occupancy': []
        }

    def calculate_trend(self, recent_infections):
        """Regressão linear para calcular tendência (slope)."""
        if len(recent_infections) < 2:
            return 0.0
        x = np.arange(len(recent_infections))
        y = np.array(recent_infections, dtype=float)
        coeffs = np.polyfit(x, y, 1)
        return float(coeffs[0])
    
    def update_threshold(self, n_infected, day):
        """Atualiza limiar a cada update_interval dias."""
        
        if day % self.update_interval != 0:
            return self.current_threshold, False
        
        if len(n_infected) < self.trend_window:
            return self.current_threshold, False
        
        recent = n_infected[-self.trend_window:]
        trend = self.calculate_trend(recent)
        
        # Normaliza pelo tamanho da população para escalar corretamente
        # com betas maiores (calibrado = 0.037, não 0.016)
        trend_normalized = trend / max(1.0, np.mean(recent))
        adjustment = -trend_normalized * self.aggressiveness
        
        new_threshold = np.clip(
            self.current_threshold + adjustment,
            self.min_threshold,
            self.max_threshold
        )
        self.current_threshold = new_threshold
        
        return new_threshold, True, trend
    
    def should_quarantine(self, risk_scores, current_threshold=None):
        if current_threshold is None:
            current_threshold = self.current_threshold
        return risk_scores >= current_threshold
    
    def step(self, n_infected, risk_scores, hospital_occupancy, day):
        """Executa um passo de simulação (1 dia)."""
        
        if isinstance(n_infected, (list, np.ndarray)):
            n_inf_today = float(n_infected[-1]) if len(n_infected) > 0 else 0.0
            all_infected = list(n_infected)
        else:
            n_inf_today = float(n_infected)
            all_infected = self.history['n_infected'] + [n_infected]
        
        update_result = self.update_threshold(all_infected, day)
        
        if len(update_result) == 3:
            new_threshold, updated, trend = update_result
        else:
            new_threshold, updated = update_result
            trend = 0.0
        
        quarantine_mask = self.should_quarantine(risk_scores, new_threshold)
        
        self.history['day'].append(day)
        self.history['n_infected'].append(n_inf_today)
        self.history['threshold'].append(new_threshold)
        self.history['trend'].append(trend)
        self.history['n_quarantined'].append(int(quarantine_mask.sum()))
        self.history['hospital_occupancy'].append(float(hospital_occupancy))
        
        return {
            'quarantine_mask': quarantine_mask,
            'current_threshold': new_threshold,
            'threshold_updated': updated,
            'trend': trend,
        }


class PolicyComparison:
    """
    Compara desempenho: Política Adaptativa vs Fixas (Lockdown, Risk_Targeted).

    IMPORTANTE: Usa o mesmo beta_calibrated das simulações principais para
    que os resultados sejam comparáveis com os demais blocos do TCC.
    """
    
    def __init__(self, n_days=365, pop_size=10000, beta_calibrated=None,
                 warmup_days=30):
        """
        Parâmetros:
        -----------
        Nota: zone_assignment NÃO é um parâmetro desta classe intencionalmente.
        PolicyComparison usa um SEIR diferencial próprio (não o Covasim), portanto
        não há pessoas individuais para associar a zonas. A camada espacial pertence
        ao Covasim via UrbanGeography/DigitalTwinPolicy. Isso é uma limitação
        declarada no TCC — resultados desta classe são qualitativos.

        n_days : int
            Duração da simulação em dias

        pop_size : int
            Tamanho da população

        beta_calibrated : float, optional
            β do cenário de alta transmissão (opcional).
            Se None, usa 0.016 (padrão Covasim).
            Deve ser o mesmo valor passado para run_monte_carlo().

        warmup_days : int
            Dias iniciais sem política ativa — a epidemia cresce livremente
            antes de qualquer quarentena ser aplicada.
            Simula o período de detecção inicial antes da resposta institucional.
            Padrão: 30 dias (realista para resposta governamental).
        """
        self.n_days = n_days
        self.pop_size = pop_size
        self.warmup_days = warmup_days

        # usa beta calibrado se disponível
        self.beta_base = beta_calibrated if beta_calibrated is not None else 0.016
        self.beta_source = (
            f"alta transmissão ({beta_calibrated:.6f})"
            if beta_calibrated is not None
            else "padrão Covasim (0.016)"
        )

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
        Simula trajetória SEIR usando frações populacionais [0,1].

        O modelo opera em frações (s, e, i, r) em vez de contagens absolutas.
        Isso resolve o problema de escala com pop_size=10000 onde contagens
        absolutas pequenas causam extinção estocástica prematura.

        Ao final, frações são multiplicadas por pop_size para exibição.
        """

        # Condições iniciais em FRAÇÕES (0 a 1)
        i0 = 0.001   # 0.1% infectados inicialmente
        s0 = 1.0 - i0
        e0 = 0.0
        r0 = 0.0

        s, e, i, r = s0, e0, i0, r0

        # Parâmetros epidemiológicos
        # IMPORTANTE: o beta do Covasim é por contato individual, não por população.
        # No Covasim (network hybrid), cada pessoa faz ~20 contatos/dia.
        # Para o SEIR simples reproduzir o mesmo R0, precisamos:
        #   beta_seir = beta_covasim × avg_contacts
        # Sem essa correção, R0 = beta/gamma = 0.038/0.1 = 0.39 (sub-crítico)
        # Com correção: R0 = 0.038 × 20 / 0.1 = 7.6 (consistente com COVID-19)
        avg_contacts = 20        # contatos médios diários (Covasim hybrid network)
        beta  = self.beta_base * avg_contacts
        sigma = 1.0 / 5.1        # taxa de latência
        gamma = 1.0 / 10.0       # taxa de recuperação

        risk_scores = np.random.uniform(0, 1, self.pop_size)
        
        results = {
            'day': [],
            'n_infected': [],
            'n_quarantined': [],
            'hospital_occupancy': [],
            'threshold': [],
            'policy_type': policy_type
        }

        for day in range(1, self.n_days):
            # Sazonalidade leve
            seasonality = 0.9 + 0.2 * np.sin(2 * np.pi * day / 365)
            beta_seasonal = beta * seasonality

            # Risk scores variam suavemente
            risk_scores = np.clip(
                risk_scores + np.random.normal(0, 0.05, self.pop_size),
                0, 1
            )

            # WARMUP: primeiros warmup_days sem política ativa
            if day < self.warmup_days:
                threshold = self.adaptive_policy.current_threshold
                new_e = beta_seasonal * s * i
                new_i = sigma * e
                new_r = gamma * i
                s = max(0.0, s - new_e)
                e = max(0.0, e + new_e - new_i)
                i = max(0.0, i + new_i - new_r)
                r = min(1.0, r + new_r)
                results['day'].append(day)
                results['n_infected'].append(i * self.pop_size)
                results['n_quarantined'].append(0)
                results['hospital_occupancy'].append(i * 0.1)
                results['threshold'].append(threshold)
                continue

            # Política de quarentena (só ativa após warmup_days)
            if policy_type == 'adaptive':
                step_result = self.adaptive_policy.step(
                    [i * self.pop_size],
                    risk_scores,
                    i * 0.1,
                    day
                )
                quarantine_mask = step_result['quarantine_mask']
                threshold = step_result['current_threshold']

            elif policy_type == 'lockdown':
                quarantine_mask = risk_scores >= 0.5
                threshold = 0.5

            elif policy_type == 'risk_targeted':
                quarantine_mask = risk_scores >= 0.7
                threshold = 0.7

            else:
                raise ValueError(f"Policy desconhecida: {policy_type}")

            # Quarentena reduz beta efetivo proporcionalmente
            quarantine_share = quarantine_mask.sum() / self.pop_size
            quarantine_effect = np.clip(1.0 - 0.8 * quarantine_share, 0.2, 1.0)
            beta_effective = beta_seasonal * quarantine_effect

            # SEIR em frações
            new_e = beta_effective * s * i
            new_i = sigma * e
            new_r = gamma * i

            s = max(0.0, s - new_e)
            e = max(0.0, e + new_e - new_i)
            i = max(0.0, i + new_i - new_r)
            r = min(1.0, r + new_r)

            results['day'].append(day)
            results['n_infected'].append(i * self.pop_size)
            results['n_quarantined'].append(int(quarantine_mask.sum()))
            results['hospital_occupancy'].append(i * 0.1)
            results['threshold'].append(threshold)
        
        return pd.DataFrame(results)
    
    def compare_all_policies(self):
        """Executa simulação para 3 políticas e retorna comparação."""
        
        print(f"     Beta em uso: {self.beta_source}")
        results = {}
        
        for policy in ['adaptive', 'lockdown', 'risk_targeted']:
            print(f"     Simulando política: {policy}...")
            self.adaptive_policy.reset_history()
            results[policy] = self.simulate_infections_trajectory(policy)
        
        return results
    
    def plot_comparison(self, results, output_dir='output'):
        """Plota comparação de 3 políticas."""
        
        import os
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        fig.suptitle(
            f'Política Adaptativa vs Políticas Fixas — Nível 3\n'
            f'(Beta: {self.beta_source})',
            fontsize=13, fontweight='bold'
        )
        
        colors = {'adaptive': 'green', 'lockdown': 'red', 'risk_targeted': 'orange'}
        labels = {'adaptive': 'Adaptativa', 'lockdown': 'Lockdown', 'risk_targeted': 'Gêmeo Digital'}
        
        # Plot 1: Trajetória de infecções
        ax = axes[0, 0]
        for policy, df in results.items():
            ax.plot(df['day'], df['n_infected'],
                   label=labels[policy], color=colors[policy],
                   linewidth=2, alpha=0.85)
        ax.set_xlabel('Dia', fontweight='bold')
        ax.set_ylabel('Infectados Ativos', fontweight='bold')
        ax.set_title('1. Trajetória de Infecções Ativas', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 2: Pessoas em quarentena
        ax = axes[0, 1]
        for policy, df in results.items():
            ax.plot(df['day'], df['n_quarantined'],
                   label=labels[policy], color=colors[policy],
                   linewidth=2, alpha=0.85)
        ax.set_xlabel('Dia', fontweight='bold')
        ax.set_ylabel('Pessoas em Quarentena', fontweight='bold')
        ax.set_title('2. Pessoas em Quarentena por Dia', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 3: Limiar adaptativo ao longo do tempo
        ax = axes[1, 0]
        df_adaptive = results['adaptive']
        ax.plot(df_adaptive['day'], df_adaptive['threshold'],
               color=colors['adaptive'], linewidth=2.5, label='Threshold Adaptativo')
        ax.axhline(0.5, color=colors['lockdown'], linestyle='--',
                  linewidth=2, label='Lockdown (0.5 fixo)', alpha=0.7)
        ax.axhline(0.7, color=colors['risk_targeted'], linestyle='--',
                  linewidth=2, label='Gêmeo Digital (0.7 fixo)', alpha=0.7)
        ax.set_xlabel('Dia', fontweight='bold')
        ax.set_ylabel('Limiar de Quarentena', fontweight='bold')
        ax.set_title('3. Evolução do Limiar Adaptativo', fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0.2, 1.0)
        
        # Plot 4: Quarentena total acumulada (PDR proxy)
        ax = axes[1, 1]
        for policy, df in results.items():
            cumulative_quar = np.cumsum(df['n_quarantined'])
            ax.plot(df['day'], cumulative_quar,
                   label=labels[policy], color=colors[policy],
                   linewidth=2, alpha=0.85)
        ax.set_xlabel('Dia', fontweight='bold')
        ax.set_ylabel('Quarentenas Acumuladas (PDR proxy)', fontweight='bold')
        ax.set_title('4. Custo Social Acumulado (PDR)', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/09_adaptive_policy_comparison.png',
                   dpi=300, bbox_inches='tight')
        print(f"\n     Gráfico salvo: {output_dir}/09_adaptive_policy_comparison.png")
        plt.close()
    
    def print_comparison_summary(self, results):
        """Imprime resumo comparativo de políticas."""
        
        print("\n" + "="*70)
        print("RESUMO COMPARATIVO: POLÍTICA ADAPTATIVA vs POLÍTICAS FIXAS")
        print(f"Beta utilizado: {self.beta_source}")
        print("="*70)
        
        metrics = {}
        labels = {'adaptive': 'ADAPTATIVA', 'lockdown': 'LOCKDOWN', 'risk_targeted': 'GÊMEO DIGITAL'}
        
        for policy, df in results.items():
            peak_inf     = df['n_infected'].max()
            total_inf    = df['n_infected'].sum()
            avg_quar     = df['n_quarantined'].mean()
            total_quar   = df['n_quarantined'].sum()
            peak_hosp    = df['hospital_occupancy'].max()
            
            metrics[policy] = {
                'peak_infections': peak_inf,
                'total_infections_auc': total_inf,
                'avg_quarantined': avg_quar,
                'total_quarantined_pdr': total_quar,
                'peak_hospital': peak_hosp
            }
            
            print(f"\n{labels.get(policy, policy):.<30}")
            print(f"  Pico de infectados ativos:  {peak_inf:>10,.0f}")
            print(f"  Infecções totais (AUC):     {total_inf:>10,.0f}")
            print(f"  Média diária em quarentena: {avg_quar:>10,.0f}")
            print(f"  Total quarentenas (PDR):    {total_quar:>10,.0f}")
            print(f"  Pico ocupação hospital:     {peak_hosp:>10.1%}")
        
        print("\n" + "="*70)
        
        if 'adaptive' in metrics and 'lockdown' in metrics:
            adap = metrics['adaptive']
            lock = metrics['lockdown']
            risk = metrics.get('risk_targeted', {})

            pdr_vs_lock = (
                (lock['total_quarantined_pdr'] - adap['total_quarantined_pdr'])
                / lock['total_quarantined_pdr'] * 100
                if lock['total_quarantined_pdr'] > 0 else 0
            )
            inf_vs_lock = (
                (adap['peak_infections'] - lock['peak_infections'])
                / lock['peak_infections'] * 100
                if lock['peak_infections'] > 0 else 0
            )

            print(f"\nGANHO DA POLÍTICA ADAPTATIVA vs LOCKDOWN:")
            print(f"  PDR (quarentenas totais): {pdr_vs_lock:+.1f}% (negativo = menos restrição)")
            print(f"  Pico de infecções:        {inf_vs_lock:+.1f}% (negativo = melhor controle)")

            if risk:
                pdr_vs_risk = (
                    (risk['total_quarantined_pdr'] - adap['total_quarantined_pdr'])
                    / risk['total_quarantined_pdr'] * 100
                    if risk['total_quarantined_pdr'] > 0 else 0
                )
                print(f"\nGANHO DA POLÍTICA ADAPTATIVA vs GÊMEO DIGITAL:")
                print(f"  PDR (quarentenas totais): {pdr_vs_risk:+.1f}%")


if __name__ == '__main__':
    print("\n=== TESTE: Adaptive Policy Module ===\n")
    
    comp = PolicyComparison(n_days=365, pop_size=10000, beta_calibrated=None)
    print("Simulando 3 políticas (beta padrão)...")
    results = comp.compare_all_policies()
    comp.print_comparison_summary(results)
    comp.plot_comparison(results)
    print("\n✅ Teste completo!")