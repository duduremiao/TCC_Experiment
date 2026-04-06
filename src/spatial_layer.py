"""
Camada Espacial Avançada — Nível 3

Substitui zonas aleatórias por:
1. Distribuição espacial plausível (concentrada em centros urbanos)
2. Matriz de mobilidade origem-destino (fluxos entre zonas)
3. Modelagem de distância para risco de transmissão
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import euclidean


class UrbanGeography:
    """
    Define geografia urbana realista com N zonas.
    
    Simulando uma cidade com:
    - Centro urbano (zona 0) com alta densidade
    - Áreas residenciais (zonas 1-3) com densidade média
    - Áreas periféricas (zonas 4+) com densidade baixa
    """
    
    def __init__(self, n_zones=5, pop_size=10000):
        """
        Inicializa geografia urbana.
        
        Parâmetros:
        -----------
        n_zones : int
            Número de zonas
        
        pop_size : int
            Tamanho da população total
        """
        
        self.n_zones = n_zones
        self.pop_size = pop_size
        
        # Distribute população com concentração no centro
        self.population_distribution = self._create_population_distribution()
        
        # Cria matriz de distâncias (para risco espacial)
        self.zone_coordinates = self._create_zone_coordinates()
        self.distance_matrix = self._create_distance_matrix()
        
        # Matriz de mobilidade (fluxos entre zonas)
        self.mobility_matrix = self._create_mobility_matrix()
    
    def _create_population_distribution(self):
        """
        Distribuição de população: centro concentrado, periferia dispersa.
        
        Centro (zona 0): 40%
        Áreas médias (zonas 1-3): 45%
        Periferia (zonas 4+): 15%
        """
        
        dist = np.zeros(self.n_zones)
        
        if self.n_zones >= 1:
            dist[0] = 0.40  # Centro
        
        if self.n_zones >= 2:
            # Zonas periféricas recebem o restante em partes iguais
            # Ex: n_zones=5 → (1.0 - 0.40) / 4 = 0.15 cada
            remaining = (1.0 - 0.40) / (self.n_zones - 1)
            dist[1:] = remaining

        # Valores somam 1.0 exatamente — normalização não é necessária e
        # introduziria desvio (0.40 + 4×0.15 = 1.0 antes de qualquer operação)
        return dist
    
    def _create_zone_coordinates(self):
        """
        Cria coordenadas 2D para cada zona (útil para visualizar).
        
        Zona 0 (centro): (5, 5)
        Zonas periféricas: dispostas em círculo ao redor
        """
        
        coords = np.zeros((self.n_zones, 2))
        
        # Centro
        coords[0] = [5, 5]
        
        # Periféricas em círculo
        if self.n_zones > 1:
            angles = np.linspace(0, 2*np.pi, self.n_zones-1, endpoint=False)
            radius = 3
            for i, angle in enumerate(angles):
                coords[i+1] = [5 + radius * np.cos(angle), 5 + radius * np.sin(angle)]
        
        return coords
    
    def _create_distance_matrix(self):
        """
        Calcula matriz de distâncias Euclidianas entre zonas.
        
        Usada para definir risco de transmissão inter-zonal.
        """
        
        distance_matrix = np.zeros((self.n_zones, self.n_zones))
        
        for i in range(self.n_zones):
            for j in range(self.n_zones):
                distance_matrix[i, j] = euclidean(
                    self.zone_coordinates[i],
                    self.zone_coordinates[j]
                )
        
        return distance_matrix
    
    def _create_mobility_matrix(self):
        """
        Matriz de mobilidade origem-destino.
        
        mobility[i, j] = fração de pessoas de zona i que viajam para zona j.
        
        Regra:
        - Maior probabilidade de permanecer na própria zona (diagonal alta)
        - Distância maior = probabilidade menor de viajar
        - Centro atrai mais mobilidade inter-zonal (hub)
        """
        
        mobility = np.zeros((self.n_zones, self.n_zones))
        
        for i in range(self.n_zones):
            for j in range(self.n_zones):
                if i == j:
                    # Ficar na mesma zona (probabilidade alta)
                    mobility[i, j] = 0.7
                else:
                    # Viajar para outra zona (inversamente proporcional à distância)
                    dist = self.distance_matrix[i, j]
                    
                    # Centro (zona 0) atrai mais mobilidade
                    if j == 0:
                        attractiveness = 1.5  # Centro mais atrativo
                    else:
                        attractiveness = 1.0
                    
                    # Decai exponencialmente com distância
                    travel_prob = attractiveness * np.exp(-dist / 2.0)
                    mobility[i, j] = travel_prob
        
        # Normalizar cada linha (fazer soma = 1)
        for i in range(self.n_zones):
            mobility[i, :] = mobility[i, :] / mobility[i, :].sum()
        
        return mobility
    
    def assign_people_to_zones(self, n_people):
        """
        Atribui pessoas às zonas baseado em dist. populacional.
        
        Retorna:
        --------
        array : zone assignment para cada pessoa (0 a n_zones-1)
        """
        
        zones = np.random.choice(
            self.n_zones,
            size=n_people,
            p=self.population_distribution
        )
        
        return zones
    
    def simulate_mobility(self, current_zones, restricted_zones=None):
        """
        Simula mobilidade inter-zonal para um dia.
        
        Pessoas podem se mover entre zonas conforme matriz de mobilidade.
        
        Parâmetros:
        -----------
        current_zones : array
            Zona atual de cada pessoa
        
        restricted_zones : list, optional
            Zonas onde movimento é restringido (quarentena regional)
            Pessoas nessas zonas não viajam
        
        Retorna:
        --------
        array : novas zonas para cada pessoa
        """
        
        if restricted_zones is None:
            restricted_zones = []
        
        new_zones = current_zones.copy()
        
        for person_idx, current_zone in enumerate(current_zones):
            # Se em zona restrita, fica lá
            if current_zone in restricted_zones:
                continue
            
            # Caso contrário, probabilidade de viajar conforme mobility matrix
            destination = np.random.choice(
                self.n_zones,
                p=self.mobility_matrix[current_zone, :]
            )
            new_zones[person_idx] = destination
        
        return new_zones
    
    def get_inter_zone_transmission_risk(self, zone_i, zone_j, base_risk=0.3):
        """
        Calcula risco de transmissão entre zonas i e j.
        
        Maior risco se mesma zona (proximidade).
        Menor risco se zonas distantes.
        
        Parâmetros:
        -----------
        zone_i : int
            Zona do infectado
        
        zone_j : int
            Zona do suscetível
        
        base_risk : float
            Risco de transmissão se mesma zona
        
        Retorna:
        --------
        float : risco de transmissão [0, 1]
        """
        
        dist = self.distance_matrix[zone_i, zone_j]
        
        # Decai exponencialmente com distância
        distance_factor = np.exp(-dist / 3.0)
        
        transmission_risk = base_risk * distance_factor
        
        return np.clip(transmission_risk, 0, 1)
    
    def plot_geography(self, output_dir='output'):
        """
        Plota mapa urbano com zonas e fluxos.
        """
        
        import os
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        fig.suptitle('Geografia Urbana Avançada — Nível 3', fontsize=14, fontweight='bold')
        
        # Plot 1: Distribuição espacial
        ax = axes[0]
        
        # Plota zonas
        colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, self.n_zones))
        for z in range(self.n_zones):
            zone_pop = int(self.pop_size * self.population_distribution[z])
            ax.scatter(
                self.zone_coordinates[z, 0],
                self.zone_coordinates[z, 1],
                s=zone_pop,  # Tamanho proporcional à população
                c=[colors[z]],
                alpha=0.7,
                edgecolors='black',
                linewidth=2
            )
            ax.text(
                self.zone_coordinates[z, 0],
                self.zone_coordinates[z, 1],
                f'Z{z}\n{zone_pop:,}',
                ha='center',
                va='center',
                fontsize=10,
                fontweight='bold'
            )
        
        # Plota distâncias (linhas entre zonas)
        for i in range(self.n_zones):
            for j in range(i+1, self.n_zones):
                dist = self.distance_matrix[i, j]
                ax.plot(
                    [self.zone_coordinates[i, 0], self.zone_coordinates[j, 0]],
                    [self.zone_coordinates[i, 1], self.zone_coordinates[j, 1]],
                    'k-', alpha=0.2, linewidth=1
                )
                # Label de distância no meio
                mid_x = (self.zone_coordinates[i, 0] + self.zone_coordinates[j, 0]) / 2
                mid_y = (self.zone_coordinates[i, 1] + self.zone_coordinates[j, 1]) / 2
                ax.text(mid_x, mid_y, f'{dist:.2f}', fontsize=8, alpha=0.5)
        
        ax.set_xlim(1, 9)
        ax.set_ylim(1, 9)
        ax.set_aspect('equal')
        ax.set_title('1. Mapa Urbano (tamanho ∝ população)', fontweight='bold')
        ax.set_xlabel('Coordenada X', fontweight='bold')
        ax.set_ylabel('Coordenada Y', fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Plot 2: Matriz de mobilidade (heatmap)
        ax = axes[1]
        im = ax.imshow(self.mobility_matrix, cmap='YlOrRd', aspect='auto')
        
        ax.set_xticks(np.arange(self.n_zones))
        ax.set_yticks(np.arange(self.n_zones))
        ax.set_xticklabels([f'Z{i}' for i in range(self.n_zones)])
        ax.set_yticklabels([f'Z{i}' for i in range(self.n_zones)])
        
        # Adiciona valores nas células
        for i in range(self.n_zones):
            for j in range(self.n_zones):
                text = ax.text(j, i, f'{self.mobility_matrix[i, j]:.2f}',
                             ha="center", va="center", color="black", fontsize=10, fontweight='bold')
        
        ax.set_title('2. Matriz de Mobilidade O-D', fontweight='bold')
        ax.set_xlabel('Zona Destino', fontweight='bold')
        ax.set_ylabel('Zona Origem', fontweight='bold')
        plt.colorbar(im, ax=ax, label='Probabilidade de Viagem')
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/08_spatial_geography.png', dpi=300, bbox_inches='tight')
        print(f"\n✅ Mapa urbano salvo: {output_dir}/08_spatial_geography.png")
        plt.close()


if __name__ == '__main__':
    print("\n🧪 TESTE: Spatial Layer Module\n")
    
    geo = UrbanGeography(n_zones=5, pop_size=10000)
    
    print(f"🏙️ Geografia Urbana Criada")
    print(f"   Zonas: {geo.n_zones}")
    print(f"   População total: {geo.pop_size:,}")
    print(f"\n   Distribuição populacional:")
    for z in range(geo.n_zones):
        pop = int(geo.pop_size * geo.population_distribution[z])
        print(f"     Zona {z}: {geo.population_distribution[z]*100:.0f}% ({pop:,})")
    
    print(f"\n   Matriz de Mobilidade O-D:")
    print(geo.mobility_matrix.round(3))
    
    # Testa mobilidade
    zones = geo.assign_people_to_zones(1000)
    print(f"\n   Distribuição inicial de 1000 pessoas: {np.bincount(zones)}")
    
    # Simula um dia de mobilidade
    new_zones = geo.simulate_mobility(zones)
    print(f"   Distribuição após 1 dia de mobilidade: {np.bincount(new_zones, minlength=geo.n_zones)}")
    
    # Plota
    geo.plot_geography()
    
    print("\n✅ Teste completo!")
