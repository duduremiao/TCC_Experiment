"""
Análise de Robustez e Justiça — Nível 3

Testa desempenho de políticas sob:
1. Ruído de sensores (GPS, temperatura)
2. Viés/desigualdade na implementação
3. Equidade entre regiões geográficas
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


class SensorNoise:
    """
    Simula ruído realista em sensores de geolocalização e temperatura.
    """
    
    def __init__(self, gps_std=50):  # metros
        """
        Inicializa modelo de ruído.
        
        Parâmetros:
        -----------
        gps_std : float
            Desvio padrão de erro GPS (metros)
        """
        self.gps_std = gps_std
    
    def add_gps_noise(self, zone_assignment, n_zones=5):
        """
        Add GPS error: algumas pessoas reportam zona errada.
        
        Probabilidade de erro = f(gps_std).
        Maior std → mais erros.
        
        Parâmetros:
        -----------
        zone_assignment : array
            Zona correta de cada pessoa
        
        n_zones : int
            Número de zonas
        
        Retorna:
        --------
        array : zona reportada com erro
        """
        
        # Erro GPS: típico ~50m em área urbana, até ~200m em área rural
        # Erro máximo ~2 zonas de distância
        error_prob = min(0.3, self.gps_std / 100)  # 50m → 15%, 200m → 30%
        
        noisy_zones = zone_assignment.copy()
        
        # Pessoas com erro GPS
        error_mask = np.random.random(len(zone_assignment)) < error_prob
        
        # Desloca zona aleatoriamente
        for idx in np.where(error_mask)[0]:
            delta = np.random.choice([-1, 0, 1])  # -1, 0, +1 zona
            noisy_zone = (noisy_zones[idx] + delta) % n_zones
            noisy_zones[idx] = noisy_zone
        
        return noisy_zones
    
    def add_temperature_noise(self, risk_scores):
        """
        Add temperatura sensor noise: risco escore afetado.
        
        Exemplo: temperatura elevada aumenta risco (doente?)
                Mas sensor pode estar descalibrado.
        
        Parâmetros:
        -----------
        risk_scores : array
            Vetor de risco [0, 1]
        
        Retorna:
        --------
        array : risco com ruído de sensor
        """
        
        # Adiciona ruído Gaussiano
        noise = np.random.normal(0, 0.05, len(risk_scores))
        noisy_scores = np.clip(risk_scores + noise, 0, 1)
        
        return noisy_scores


class FairnessAnalysis:
    """
    Analisa equidade: distribuição de quarentenas, 
    casos, óbitos por zona geográfica.
    """
    
    def __init__(self, n_zones=5):
        """
        Inicializa análise de equidade.
        """
        self.n_zones = n_zones
        self.results = {}
    
    def calculate_gini_coefficient(self, variable_per_zone):
        """
        Calcula Coeficiente de Gini (medida de desigualdade).
        
        Gini = 0 → igualdade perfeita
        Gini = 1 → desigualdade máxima (tudo em 1 zona)
        
        Parâmetros:
        -----------
        variable_per_zone : array
            Valor para cada zona (ex: n quarentenas por zona)
        
        Retorna:
        --------
        float : Gini ∈ [0, 1]
        """
        
        x = np.array(variable_per_zone)
        sorted_x = np.sort(x)
        n = len(x)
        
        numerator = 2 * np.sum((np.arange(1, n+1)) * sorted_x)
        denominator = n * np.sum(x)
        
        gini = (numerator / denominator) - (n + 1) / n
        
        return max(0, gini)  # Garante ≥ 0
    
    def analyze_regional_disparities(self, zone_assignment, quarantine_mask, 
                                     infection_by_person, deaths_by_person):
        """
        Analisa desigualdade regional em quarentenas e resultados.
        
        Parâmetros:
        -----------
        zone_assignment : array
            Zona de cada pessoa
        
        quarantine_mask : array
            Quem está em quarentena
        
        infection_by_person : array
            Se cada pessoa foi infectada
        
        deaths_by_person : array
            Se cada pessoa morreu
        
        Retorna:
        --------
        dict : estatísticas por zona
        """
        
        results = {
            'zone': [],
            'population': [],
            'n_quarantined': [],
            'quarantine_rate': [],
            'n_infected': [],
            'infection_rate': [],
            'n_deaths': [],
            'death_rate': [],
            'case_fatality_rate': []
        }
        
        for z in range(self.n_zones):
            zone_mask = (zone_assignment == z)
            pop_zone = zone_mask.sum()
            
            n_quarantined = quarantine_mask[zone_mask].sum()
            n_infected = infection_by_person[zone_mask].sum()
            n_deaths = deaths_by_person[zone_mask].sum()
            
            quarantine_rate = n_quarantined / pop_zone if pop_zone > 0 else 0
            infection_rate = n_infected / pop_zone if pop_zone > 0 else 0
            death_rate = n_deaths / pop_zone if pop_zone > 0 else 0
            cfr = n_deaths / n_infected if n_infected > 0 else 0
            
            results['zone'].append(z)
            results['population'].append(pop_zone)
            results['n_quarantined'].append(n_quarantined)
            results['quarantine_rate'].append(quarantine_rate)
            results['n_infected'].append(n_infected)
            results['infection_rate'].append(infection_rate)
            results['n_deaths'].append(n_deaths)
            results['death_rate'].append(death_rate)
            results['case_fatality_rate'].append(cfr)
        
        self.results['by_zone'] = pd.DataFrame(results)
        
        # Calcula medidas de desigualdade
        quarantine_rates = np.array(results['quarantine_rate'])
        infection_rates = np.array(results['infection_rate'])
        death_rates = np.array(results['death_rate'])
        
        self.results['gini_quarantine'] = self.calculate_gini_coefficient(quarantine_rates)
        self.results['gini_infection'] = self.calculate_gini_coefficient(infection_rates)
        self.results['gini_death'] = self.calculate_gini_coefficient(death_rates)
        
        # Teste de homogeneidade (chi-square)
        observed_quarantine = np.array(results['n_quarantined'])
        expected_quarantine = np.mean(observed_quarantine)
        
        if expected_quarantine > 0:
            chi2, p_value = stats.chisquare(observed_quarantine + 1)  # +1 para evitar zeros
            self.results['chi2_quarantine'] = chi2
            self.results['p_value_quarantine'] = p_value
        
        return self.results


class RobustnessTest:
    """
    Executa testes de robustez: múltiplos níveis de ruído de sensores.
    """
    
    def __init__(self, n_zones=5, pop_size=10000):
        """
        Inicializa testes de robustez.
        """
        self.n_zones = n_zones
        self.pop_size = pop_size
    
    def run_robustness_sweep(self, noise_levels=[0.0, 0.05, 0.1, 0.15, 0.2]):
        """
        Testa desempenho sob múltiplos níveis de ruído.
        
        Parâmetros:
        -----------
        noise_levels : list
            Desvios padrão de GPS (metros)
        
        Retorna:
        --------
        dict : resultados por nível de ruído
        """
        
        results = {
            'noise_level': [],
            'gini_quarantine': [],
            'gini_infection': [],
            'gini_death': [],
            'mean_quarantine_rate': [],
            'std_quarantine_rate': [],
            'mean_infection_rate': [],
            'std_infection_rate': [],
            'peak_infections': [],
            'total_deaths': []
        }
        
        # Atribui pessoas a zonas
        zone_assignment = np.random.choice(self.n_zones, self.pop_size)
        
        # Risco base
        risk_scores = np.random.uniform(0, 1, self.pop_size)
        
        for noise_std in noise_levels:
            print(f"   Testando ruído GPS: {noise_std}m...")
            
            sensor = SensorNoise(gps_std=noise_std)
            
            # Simula with ruído
            noisy_zones = sensor.add_gps_noise(zone_assignment, self.n_zones)
            noisy_risk = sensor.add_temperature_noise(risk_scores)
            
            # Decisão de quarentena com dados ruidosos
            quarantine_threshold = 0.7
            quarantine_mask = noisy_risk >= quarantine_threshold
            
            # Simula infecções (SEIR simplificado)
            # Risco: quem tem zona diferente reportada pode ser identificado incorretamente
            infection_mask = np.random.random(self.pop_size) < (risk_scores * 0.1)
            death_mask = np.random.random(self.pop_size) < (infection_mask * 0.02)
            
            # Análise de equidade
            fairness = FairnessAnalysis(self.n_zones)
            fairness.analyze_regional_disparities(
                zone_assignment,  # Usa zona REAL
                quarantine_mask,  # Quarentenas com dados ruidosos
                infection_mask,
                death_mask
            )
            
            df_zone = fairness.results['by_zone']
            
            results['noise_level'].append(noise_std)
            results['gini_quarantine'].append(fairness.results['gini_quarantine'])
            results['gini_infection'].append(fairness.results['gini_infection'])
            results['gini_death'].append(fairness.results['gini_death'])
            results['mean_quarantine_rate'].append(df_zone['quarantine_rate'].mean())
            results['std_quarantine_rate'].append(df_zone['quarantine_rate'].std())
            results['mean_infection_rate'].append(df_zone['infection_rate'].mean())
            results['std_infection_rate'].append(df_zone['infection_rate'].std())
            results['peak_infections'].append(infection_mask.sum())
            results['total_deaths'].append(death_mask.sum())
        
        return pd.DataFrame(results)
    
    def plot_robustness_results(self, df_robustness, output_dir='output'):
        """
        Plota resultados de robustez.
        """
        
        import os
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle('Análise de Robustez e Justiça — Nível 3', 
                     fontsize=14, fontweight='bold')
        
        # Plot 1: Gini Quarentena
        ax = axes[0, 0]
        ax.plot(df_robustness['noise_level'], df_robustness['gini_quarantine'], 
               'ro-', linewidth=2, markersize=8, label='Gini Quarentena')
        ax.fill_between(df_robustness['noise_level'], 
                        df_robustness['gini_quarantine'],
                        alpha=0.3, color='red')
        ax.set_xlabel('Ruído GPS (metros)', fontweight='bold')
        ax.set_ylabel('Coeficiente Gini', fontweight='bold')
        ax.set_title('1. Desigualdade em Quarentenas', fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 0.5)
        
        # Plot 2: Gini Infecções
        ax = axes[0, 1]
        ax.plot(df_robustness['noise_level'], df_robustness['gini_infection'], 
               'go-', linewidth=2, markersize=8, label='Gini Infecções')
        ax.fill_between(df_robustness['noise_level'],
                        df_robustness['gini_infection'],
                        alpha=0.3, color='green')
        ax.set_xlabel('Ruído GPS (metros)', fontweight='bold')
        ax.set_ylabel('Coeficiente Gini', fontweight='bold')
        ax.set_title('2. Desigualdade em Infecções', fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 0.5)
        
        # Plot 3: Gini Óbitos
        ax = axes[0, 2]
        ax.plot(df_robustness['noise_level'], df_robustness['gini_death'],
               'ko-', linewidth=2, markersize=8, label='Gini Óbitos')
        ax.fill_between(df_robustness['noise_level'],
                        df_robustness['gini_death'],
                        alpha=0.3, color='black')
        ax.set_xlabel('Ruído GPS (metros)', fontweight='bold')
        ax.set_ylabel('Coeficiente Gini', fontweight='bold')
        ax.set_title('3. Desigualdade em Óbitos', fontweight='bold')
        ax.grid(True, alpha=0.3)
        max_gini_death = float(df_robustness['gini_death'].max())
        ax.set_ylim(0, max(0.5, max_gini_death * 1.1))
        
        # Plot 4: Taxa de Quarentena
        ax = axes[1, 0]
        ax.errorbar(df_robustness['noise_level'],
                   df_robustness['mean_quarantine_rate'],
                   yerr=df_robustness['std_quarantine_rate'],
                   fmt='bs-', linewidth=2, markersize=8, capsize=5, label='Taxa Quarentena')
        ax.set_xlabel('Ruído GPS (metros)', fontweight='bold')
        ax.set_ylabel('Taxa de Quarentena', fontweight='bold')
        ax.set_title('4. Taxa de Quarentena (mean ± std)', fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Plot 5: Taxa de Infecção
        ax = axes[1, 1]
        ax.errorbar(df_robustness['noise_level'],
                   df_robustness['mean_infection_rate'],
                   yerr=df_robustness['std_infection_rate'],
                   fmt='cs-', linewidth=2, markersize=8, capsize=5, label='Taxa Infecção')
        ax.set_xlabel('Ruído GPS (metros)', fontweight='bold')
        ax.set_ylabel('Taxa de Infecção', fontweight='bold')
        ax.set_title('5. Taxa de Infecção (mean ± std)', fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Plot 6: Impacto em Saúde
        ax = axes[1, 2]
        ax2 = ax.twinx()
        
        ax.plot(df_robustness['noise_level'], df_robustness['peak_infections'],
               'mo-', linewidth=2, markersize=8, label='Pico de Infecções')
        ax2.plot(df_robustness['noise_level'], df_robustness['total_deaths'],
                'rs-', linewidth=2, markersize=8, label='Total de Óbitos')
        
        ax.set_xlabel('Ruído GPS (metros)', fontweight='bold')
        ax.set_ylabel('Pico de Infecções', fontweight='bold', color='m')
        ax2.set_ylabel('Total de Óbitos', fontweight='bold', color='r')
        ax.set_title('6. Impacto em Saúde', fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='y', labelcolor='m')
        ax2.tick_params(axis='y', labelcolor='r')
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/10_robustness_fairness_analysis.png', dpi=300, bbox_inches='tight')
        print(f"\n✅ Análise de robustez salva: {output_dir}/10_robustness_fairness_analysis.png")
        plt.close()
    
    def print_robustness_summary(self, df_robustness):
        """
        Imprime resumo da análise de robustez.
        """
        
        print("\n" + "="*70)
        print("ANÁLISE DE ROBUSTEZ: IMPACTO DE RUÍDO DE SENSORES")
        print("="*70)
        
        print("\nDesigualdade no Sistema (Coeficiente Gini):")
        print(f"{'Ruído GPS':>15} {'Gini Quar':>15} {'Gini Inf':>15} {'Gini Óbitos':>15}")
        print("-" * 65)
        
        for idx, row in df_robustness.iterrows():
            print(f"{row['noise_level']:>14.1f}m {row['gini_quarantine']:>14.3f} "
                  f"{row['gini_infection']:>14.3f} {row['gini_death']:>14.3f}")
        
        print("\n" + "="*70)
        print("CONCLUSÕES:")
        print("="*70)
        
        # Tendências
        gini_quar_change = df_robustness['gini_quarantine'].iloc[-1] - df_robustness['gini_quarantine'].iloc[0]
        gini_inf_change = df_robustness['gini_infection'].iloc[-1] - df_robustness['gini_infection'].iloc[0]
        gini_death_change = df_robustness['gini_death'].iloc[-1] - df_robustness['gini_death'].iloc[0]
        
        print(f"\nMudança em Gini (sem ruído → ruído máximo):")
        print(f"  Quarentenas:  {gini_quar_change:+.3f} ({'PIOR' if gini_quar_change > 0 else 'MELHOR'})")
        print(f"  Infecções:    {gini_inf_change:+.3f} ({'PIOR' if gini_inf_change > 0 else 'MELHOR'})")
        print(f"  Óbitos:       {gini_death_change:+.3f} ({'PIOR' if gini_death_change > 0 else 'MELHOR'})")
        
        # Recomendações
        if gini_quar_change < -0.05:
            print(f"\n✅ POSITIVO: Sistema torna-se MENOS desigual com ruído")
        elif gini_quar_change > 0.05:
            print(f"\n⚠️  PREOCUPANTE: Sistema torna-se MAIS desigual com ruído")
        else:
            print(f"\n⚫ NEUTRO: Sistema é ROBUSTO a ruído de sensores")


if __name__ == '__main__':
    print("\n🧪 TESTE: Robustness & Fairness Module\n")
    
    tester = RobustnessTest(n_zones=5, pop_size=10000)
    
    print("🔄 Executando testes de robustez...")
    df_results = tester.run_robustness_sweep(
        noise_levels=[0.0, 50, 100, 150, 200]
    )
    
    tester.print_robustness_summary(df_results)
    tester.plot_robustness_results(df_results)
    
    print("\n✅ Teste completo!")
