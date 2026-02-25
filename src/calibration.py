"""
Calibração com Dados Reais — Nível 3

Ajusta parâmetros epidemiológicos (β, σ, γ) contra série histórica real.
Usa otimização para minimizar erro entre simulação e dados observados.

Suporta:
1. Carregar série histórica de infecções/mortes reais
2. Ajustar parâmetros via optimization (scipy.optimize)
3. Validação em período holdout separado (treino/teste)
4. Análise de sensibilidade de parâmetros calibrados
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from functools import lru_cache


class EpidemiologicalCalibration:
    """
    Classe para calibração de parâmetros epidemiológicos.
    
    Parâmetros padrão (Covasim):
    - beta: 0.016 (transmissibilidade)
    - sigma: 1/5.1 = 0.196 (taxa latência)
    - gamma: 1/10 = 0.1 (taxa recuperação)
    """
    
    def __init__(self, real_data_csv=None, train_end_day=250, test_start_day=251):
        """
        Inicializa calibração.
        
        Parâmetros:
        -----------
        real_data_csv : str, optional
            Caminho para CSV com colunas: day, cases, deaths (acumulado)
        
        train_end_day : int
            Dia final do período de treino (antes deste)
        
        test_start_day : int
            Dia inicial do período de teste (holdout)
        """
        
        self.train_end_day = train_end_day
        self.test_start_day = test_start_day
        
        # Parâmetros padrão do Covasim
        self.params_default = {
            'beta': 0.016,
            'sigma': 1/5.1,
            'gamma': 1/10,
        }
        
        self.params_calibrated = self.params_default.copy()
        self.fit_history = None
        
        # Carregar dados
        if real_data_csv:
            self.data_real = pd.read_csv(real_data_csv)
        else:
            # Dados sintéticos para demonstração
            self.data_real = self._generate_synthetic_data()
    
    def _generate_synthetic_data(self, n_days=365, peak_day=100, peak_cases=8000):
        """
        Gera série sintética realista (COVID-like) para demonstração.
        
        Parâmetros:
        -----------
        n_days : int
            Duração da série
        
        peak_day : int
            Dia de pico de infecções
        
        peak_cases : int
            Número máximo de infecções por dia
        """
        
        # Função logística com pico em peak_day
        days = np.arange(n_days)
        
        # Curva de infecções (estilo SEIR com pico)
        daily_cases = peak_cases * np.exp(-(days - peak_day)**2 / (2 * 30**2))
        
        # Adiciona ruído realista
        daily_cases += np.random.normal(0, peak_cases * 0.05, n_days)
        daily_cases = np.maximum(daily_cases, 0)  # Não-negativos
        
        # Casos acumulados
        cumulative_cases = np.cumsum(daily_cases)
        
        # Mortes = 1% dos casos (taxa de mortalidade simplificada)
        daily_deaths = daily_cases * 0.01
        cumulative_deaths = np.cumsum(daily_deaths)
        
        return pd.DataFrame({
            'day': days,
            'daily_cases': daily_cases,
            'cumulative_cases': cumulative_cases,
            'daily_deaths': daily_deaths,
            'cumulative_deaths': cumulative_deaths,
        })
    
    def simulate_seir(self, beta, sigma, gamma, n_days=365, pop_size=10000, init_infected=10):
        """
        Simula modelo SEIR simples (sem Covasim, para demonstração).
        
        Retorna série de casos diários.
        """
        
        # Inicialização
        S = pop_size - init_infected
        E = 0
        I = init_infected
        R = 0
        
        daily_cases = []
        daily_infected = []
        
        for day in range(n_days):
            # Novos expostos
            dE = (beta * S * I / pop_size)
            
            # Novos infectados
            dI = (sigma * E)
            
            # Novos recuperados
            dR = (gamma * I)
            
            # Casos diários = dI (saindo de E)
            daily_cases.append(max(0, dI))
            daily_infected.append(max(0, I))
            
            # Atualizar
            S -= dE
            E += dE - dI
            I += dI - dR
            R += dR
            
            # Garantir não-negativos
            S = max(0, S)
            E = max(0, E)
            I = max(0, I)
            R = max(0, R)
        
        return np.array(daily_cases), np.array(daily_infected)
    
    def objective_function(self, params, metric='mae'):
        """
        Função de erro para otimização.
        
        Simula com parâmetros dados e compara com dados reais.
        
        Parâmetros:
        -----------
        params : array
            [beta, sigma_rate, gamma_rate]
        
        metric : str
            'mae' = Mean Absolute Error
            'mse' = Mean Squared Error
            'rmse' = Root MSE
        
        Retorna:
        --------
        float : erro total (a minimizar)
        """
        
        # params = [beta, latent_days, infectious_days]
        beta, sigma_rate, gamma_rate = params

        # Constraints: parâmetros devem ser positivos e em faixas epidemiológicas plausíveis
        if (
            beta <= 0 or beta > 0.05 or
            sigma_rate < 1.0 or sigma_rate > 14.0 or
            gamma_rate < 1.0 or gamma_rate > 30.0
        ):
            return 1e10  # Penalidade por fora do range
        
        # Simula
        try:
            daily_sim, _ = self.simulate_seir(
                beta=beta,
                sigma=1/sigma_rate,
                gamma=1/gamma_rate,
                n_days=self.train_end_day
            )
        except:
            return 1e10
        
        # Casos acumulados simulados
        cumulative_sim = np.cumsum(daily_sim)
        
        # Dados reais até train_end_day
        data_train = self.data_real[self.data_real['day'] < self.train_end_day].copy()
        
        if len(data_train) == 0:
            return 1e10
        
        # Normaliza para mesma escala (os dados podem estar em escalas diferentes)
        real_cases = data_train['cumulative_cases'].values
        
        # Redimensiona simulação para mesma amplitude
        if cumulative_sim.max() > 0:
            scale_factor = real_cases.max() / cumulative_sim.max()
            cumulative_sim = cumulative_sim * scale_factor
        
        # Calcula erro
        n_points = min(len(cumulative_sim), len(real_cases))
        sim_trimmed = cumulative_sim[:n_points]
        real_trimmed = real_cases[:n_points]
        
        if metric == 'mae':
            error = np.mean(np.abs(sim_trimmed - real_trimmed))
        elif metric == 'mse':
            error = np.mean((sim_trimmed - real_trimmed)**2)
        elif metric == 'rmse':
            error = np.sqrt(np.mean((sim_trimmed - real_trimmed)**2))
        else:
            error = np.mean(np.abs(sim_trimmed - real_trimmed))
        
        return error
    
    def calibrate(self, initial_params=None, method='Nelder-Mead'):
        """
        Realiza otimização de parâmetros.
        
        Parâmetros:
        -----------
        initial_params : array, optional
            [beta, sigma_rate, gamma_rate]
            Se None, usa defaults
        
        method : str
            Método de otimização ('Nelder-Mead', 'Powell', 'L-BFGS-B')
        
        Retorna:
        --------
        dict : paramêtros otimizados + histórico de fit
        """
        
        if initial_params is None:
            initial_params = [
                self.params_default['beta'],
                1/self.params_default['sigma'],
                1/self.params_default['gamma']
            ]
        
        print(f"\n🔧 Iniciando calibração ({method})...")
        print(f"   Parâmetros iniciais:")
        print(f"     beta = {initial_params[0]:.6f}")
        print(f"     sigma (1/x) = {initial_params[1]:.2f}")
        print(f"     gamma (1/x) = {initial_params[2]:.2f}")
        
        # Otimização
        result = minimize(
            self.objective_function,
            initial_params,
            method=method,
            options={'maxiter': 500, 'xatol': 1e-6, 'fatol': 1e-6}
        )
        
        # Extrai parâmetros calibrados
        beta_cal, sigma_rate_cal, gamma_rate_cal = result.x
        
        self.params_calibrated = {
            'beta': beta_cal,
            'sigma': 1/sigma_rate_cal,
            'gamma': 1/gamma_rate_cal,
        }
        
        print(f"\n✅ Calibração concluída!")
        print(f"   Parâmetros calibrados:")
        print(f"     beta = {beta_cal:.6f} (era {initial_params[0]:.6f})")
        print(f"     sigma (1/x) = {sigma_rate_cal:.2f} (era {initial_params[1]:.2f})")
        print(f"     gamma (1/x) = {gamma_rate_cal:.2f} (era {initial_params[2]:.2f})")
        print(f"   Erro final (MAE): {result.fun:.2f}")
        
        return {
            'success': result.success,
            'params': self.params_calibrated,
            'error': result.fun,
            'niterations': result.nit,
        }
    
    def validate_on_holdout(self):
        """
        Valida modelo calibrado em período separado (holdout).
        
        Retorna:
        --------
        dict : métricas de validação
        """
        
        print(f"\n🧪 Validando em período holdout (dias {self.test_start_day}-{self.data_real['day'].max()})...")
        
        # Simula com parâmetros calibrados em período de teste
        daily_sim, _ = self.simulate_seir(
            beta=self.params_calibrated['beta'],
            sigma=self.params_calibrated['sigma'],
            gamma=self.params_calibrated['gamma'],
            n_days=int(self.data_real['day'].max()) + 1
        )
        
        cumulative_sim = np.cumsum(daily_sim)
        
        # Dados reais no holdout
        data_test = self.data_real[
            (self.data_real['day'] >= self.test_start_day)
        ].copy()
        
        real_cases = data_test['cumulative_cases'].values
        days_test = data_test['day'].values
        
        # Redimensiona simulação
        if cumulative_sim.max() > 0:
            scale_factor = real_cases.max() / cumulative_sim.max()
            cumulative_sim = cumulative_sim * scale_factor
        
        # Extrai período de teste
        sim_test = cumulative_sim[self.test_start_day:self.test_start_day+len(real_cases)]
        
        # Calcula erros
        mae = np.mean(np.abs(sim_test - real_cases))
        rmse = np.sqrt(np.mean((sim_test - real_cases)**2))
        corr = np.corrcoef(sim_test, real_cases)[0, 1] if len(sim_test) > 1 else 0
        
        print(f"\n   MAE (holdout):  {mae:.2f}")
        print(f"   RMSE (holdout): {rmse:.2f}")
        print(f"   Correlação:     {corr:.3f}")
        
        if mae < 100 and corr > 0.7:
            print(f"   ✅ Modelo adequado! (MAE < 100, corr > 0.7)")
        else:
            print(f"   ⚠️ Modelo em desenvolvimento (ajustar parâmetros ou dados)")
        
        return {
            'mae': mae,
            'rmse': rmse,
            'correlation': corr,
            'sim_test': sim_test,
            'real_test': real_cases,
            'days_test': days_test,
        }
    
    def plot_calibration_results(self, output_dir='output'):
        """
        Plota resultados de calibração vs dados reais.
        """
        
        import os
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Calibração de Parâmetros Epidemiológicos — Nível 3', 
                     fontsize=14, fontweight='bold')
        
        # Simula com ambos parâmetros
        daily_default, _ = self.simulate_seir(
            beta=self.params_default['beta'],
            sigma=self.params_default['sigma'],
            gamma=self.params_default['gamma'],
            n_days=365
        )
        
        daily_calibrated, _ = self.simulate_seir(
            beta=self.params_calibrated['beta'],
            sigma=self.params_calibrated['sigma'],
            gamma=self.params_calibrated['gamma'],
            n_days=365
        )
        
        cum_default = np.cumsum(daily_default)
        cum_calibrated = np.cumsum(daily_calibrated)
        
        # Normalizar
        cum_real = self.data_real['cumulative_cases'].values
        if cum_default.max() > 0:
            cum_default = cum_default * (cum_real.max() / cum_default.max())
        if cum_calibrated.max() > 0:
            cum_calibrated = cum_calibrated * (cum_real.max() / cum_calibrated.max())
        
        days = self.data_real['day'].values
        
        # Plot 1: Treino
        ax = axes[0, 0]
        data_train = self.data_real[self.data_real['day'] < self.train_end_day]
        ax.plot(data_train['day'], data_train['cumulative_cases'], 
               'ko', linewidth=2.5, markersize=6, label='Dados Reais (Treino)')
        ax.plot(days[:self.train_end_day], cum_default[:self.train_end_day],
               'r--', linewidth=2, label='Modelo Padrão')
        ax.plot(days[:self.train_end_day], cum_calibrated[:self.train_end_day],
               'g-', linewidth=2.5, label='Modelo Calibrado')
        ax.axvline(x=self.train_end_day, color='gray', linestyle=':', linewidth=2, alpha=0.7)
        ax.set_xlabel('Dias', fontweight='bold')
        ax.set_ylabel('Casos Acumulados', fontweight='bold')
        ax.set_title('1. Período de Treino', fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Plot 2: Validação (Holdout)
        ax = axes[0, 1]
        data_test = self.data_real[self.data_real['day'] >= self.test_start_day]
        ax.plot(data_test['day'], data_test['cumulative_cases'],
               'ko', linewidth=2.5, markersize=6, label='Dados Reais (Teste)')
        ax.plot(days[self.test_start_day:], cum_default[self.test_start_day:],
               'r--', linewidth=2, label='Modelo Padrão')
        ax.plot(days[self.test_start_day:], cum_calibrated[self.test_start_day:],
               'g-', linewidth=2.5, label='Modelo Calibrado')
        ax.axvline(x=self.train_end_day, color='gray', linestyle=':', linewidth=2, alpha=0.7)
        ax.set_xlabel('Dias', fontweight='bold')
        ax.set_ylabel('Casos Acumulados', fontweight='bold')
        ax.set_title('2. Período de Validação (Holdout)', fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Plot 3: Séries Temporais Diárias
        ax = axes[1, 0]
        ax.plot(self.data_real['day'], self.data_real['daily_cases'],
               'ko', alpha=0.6, linewidth=1.5, label='Dados Reais')
        ax.plot(days, daily_default, 'r--', linewidth=2, label='Modelo Padrão')
        ax.plot(days, daily_calibrated, 'g-', linewidth=2.5, label='Modelo Calibrado')
        ax.axvline(x=self.train_end_day, color='gray', linestyle=':', linewidth=2, alpha=0.7)
        ax.set_xlabel('Dias', fontweight='bold')
        ax.set_ylabel('Novos Casos por Dia', fontweight='bold')
        ax.set_title('3. Série Diária de Casos', fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Plot 4: Comparação de Parâmetros
        ax = axes[1, 1]
        params_names = ['β (transmissão)', 'σ (duração latência)', 'γ (duração infecção)']
        defaults = [self.params_default['beta'], 1/self.params_default['sigma'], 1/self.params_default['gamma']]
        calibrated = [self.params_calibrated['beta'], 1/self.params_calibrated['sigma'], 1/self.params_calibrated['gamma']]
        
        x = np.arange(len(params_names))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, defaults, width, label='Padrão', color='red', alpha=0.7, edgecolor='black')
        bars2 = ax.bar(x + width/2, calibrated, width, label='Calibrado', color='green', alpha=0.7, edgecolor='black')
        
        ax.set_ylabel('Valor do Parâmetro', fontweight='bold')
        ax.set_title('4. Comparação de Parâmetros', fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(params_names, rotation=15, ha='right', fontsize=9)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Adiciona valores nas barras
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.4f}', ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/07_calibration_results.png', dpi=300, bbox_inches='tight')
        print(f"\n✅ Gráfico de calibração salvo: {output_dir}/07_calibration_results.png")
        plt.close()


if __name__ == '__main__':
    print("\n🧪 TESTE: Calibration Module\n")
    
    # Exemplo de uso
    cal = EpidemiologicalCalibration()
    
    print(f"\n📊 Dados sintéticos gerados (365 dias)")
    print(f"   Total de casos: {int(cal.data_real['cumulative_cases'].iloc[-1]):,}")
    print(f"   Pico diário: {int(cal.data_real['daily_cases'].max()):,}")
    
    # Calibra
    result = cal.calibrate()
    
    # Valida
    val_result = cal.validate_on_holdout()
    
    # Plota
    cal.plot_calibration_results()
    
    print("\n✅ Calibração completa!")
