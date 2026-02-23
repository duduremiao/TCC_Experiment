import covasim as cv
import numpy as np

class EdgeSensor:
    def __init__(self, n_people, sensitivity=0.7, specificity=0.9):
        self.sensitivity = sensitivity
        self.specificity = specificity
        
        # --- NOVIDADE: GEOLOCALIZAÇÃO ---
        # Dividimos a população em 5 Zonas (0 a 4) aleatoriamente
        self.person_zone = np.random.randint(0, 5, n_people)
        
    def measure_signals(self, sim, hotspot_zones=[]):
        """
        Recebe 'hotspot_zones': lista de zonas perigosas identificadas pela Cloud.
        """
        n = len(sim.people)
        is_sick = sim.people.symptomatic
        
        # 1. Sinais Vitais
        temps = np.random.normal(36.5, 0.3, n)
        temps[is_sick] += np.random.normal(2.0, 0.5, np.sum(is_sick))
        
        # Normalização da Temperatura
        temp_score = (temps - 37.0) / 1.5
        temp_score = np.clip(temp_score, 0, 1)
        
        # 2. Risco de Geolocalização (Edge Processing)
        geo_risk = np.zeros(n)
        
        # Verifica se o usuário mora numa zona de perigo (Hotspot)
        in_danger_zone = np.isin(self.person_zone, hotspot_zones)
        
        # Se estiver em zona de perigo, aumenta o risco
        geo_risk[in_danger_zone] = 0.3
        
        # 3. Fusão de Sensores
        final_risk = temp_score + geo_risk
        
        return np.clip(final_risk, 0, 1)

    def calculate_data_volume(self, n_people, policy_type='no_action', hotspot_zones=None, n_infectious=0):
        """
        Calcula consumo REALISTA de dados por política.
        
        Baseado em:
        - GPS tracking: 24 bytes/dia/pessoa (lat, lon, timestamp, accuracy)
        - Vitais (temp, O2, HR): 12 bytes/dia/pessoa
        - Agregação cloud: 500 bytes/dia (metadados, logs)
        - Edge processing: overhead de filtro inteligente
        """
        if hotspot_zones is None:
            hotspot_zones = []
        
        if policy_type == 'no_action':
            # ❌ SEM CONTROLE = Sistema mínimo (só logs)
            cloud_bytes = 500  # Apenas telemetria passiva/logs
            edge_bytes = 0     # Nenhum sensor ativo
            
        elif policy_type == 'lockdown_global':
            # 🔴 LOCKDOWN = Vigilância total 24/7 de TODOS
            # GPS tracking: 24 bytes × n_people
            gps_bytes = n_people * 24
            # Vitais: 12 bytes × n_people
            vitals_bytes = n_people * 12
            # Metadados: 500 bytes
            metadata = 500
            
            cloud_bytes = gps_bytes + vitals_bytes + metadata
            edge_bytes = n_people * 5  # Processamento local alto
            
        elif policy_type == 'risk_targeted':
            # 🟢 GÊMEO DIGITAL = Monitoramento inteligente
            # Calcula % de população em risco baseado em hotspots
            risk_proportion = max(0.10, min(0.40, len(hotspot_zones) / 5.0))
            people_at_risk = max(1, int(n_people * risk_proportion))
            
            # Cloud: SÓ pessoas em risco (18 bytes = GPS reduzido + vitais básicos)
            cloud_bytes = people_at_risk * 18 + 500
            
            # Edge: Processamento inteligente em TODA população (filtro)
            # 2 bytes × n_people para decisão de risco local
            edge_bytes = n_people * 2
            
        else:
            cloud_bytes = n_people * 24
            edge_bytes = n_people * 5
        
        return {
            'cloud_bytes': cloud_bytes, 
            'edge_bytes': edge_bytes
        }

class DigitalTwinPolicy(cv.Intervention):
    def __init__(self, policy_type, risk_threshold=0.7, capacity_limit=0.01):
        super().__init__()
        self.policy_type = policy_type
        self.risk_threshold = risk_threshold
        self.capacity_limit = capacity_limit
        self.sensor = None
        self.n_people = None
        
        # ← ADICIONE TODOS ESSES ATRIBUTOS
        self.pdr_accumulated = 0.0
        self.mobility_accumulated = 0.0
        self.data_sent_cloud = 0  # ← NOVO
        self.data_sent_edge = 0   # ← NOVO
        self.isolated_people = set()
        
        # Histórico
        self.history = {
            'pdr': [],
            'mobility': [],
            'zones_infectious': []
        }

    def initialize(self, sim):
        super().initialize(sim)
        self.n_people = len(sim.people)
        self.sensor = EdgeSensor(self.n_people)

    def apply(self, sim):
        # 1. Cloud Intelligence: Identificar Hotspots
        hotspot_zones = []
        if self.policy_type == 'risk_targeted':
            zones = self.sensor.person_zone
            infected = sim.people.infectious
            
            for z in range(5): # 5 Zonas
                mask = (zones == z) & infected
                count = np.count_nonzero(mask)
                total_in_zone = np.count_nonzero(zones == z)
                
                # Se > 2% da zona infectada, vira hotspot
                if total_in_zone > 0 and (count / total_in_zone) > 0.02:
                    hotspot_zones.append(z)
        
        # 2. Edge Computing
        risk_scores = self.sensor.measure_signals(sim, hotspot_zones=hotspot_zones)
        
        # Métricas de Privacidade (agora depende da política)
        vol = self.sensor.calculate_data_volume(
            self.n_people, 
            policy_type=self.policy_type,
            hotspot_zones=hotspot_zones
        )
        self.data_sent_cloud += vol['cloud_bytes']
        self.data_sent_edge += vol['edge_bytes']
        
        # 3. Decisão da Política
        new_quarantine = np.zeros(self.n_people, dtype=bool)
        
        if self.policy_type == 'lockdown_global':
            symptomatic_share = np.count_nonzero(sim.people.symptomatic) / self.n_people
            if symptomatic_share > self.capacity_limit:
                new_quarantine[:] = True 
        
        elif self.policy_type == 'risk_targeted':
            high_risk_mask = risk_scores > self.risk_threshold
            new_quarantine[high_risk_mask] = True
            
        # Aplicação
        to_quarantine = np.where(new_quarantine)[0]
        sim.people.quarantined[to_quarantine] = True
        
        # --- COLETA DE DADOS ---
        # 1. PDR
        daily_pdr = np.sum(sim.people.quarantined)
        self.pdr_accumulated += daily_pdr
        self.history['pdr'].append(daily_pdr)
        
        # ← NOVO: Calcula mobilidade do dia
        n_isolated = np.sum(sim.people.quarantined)
        n_restricted_region = 0  # Você pode calcular se tiver regiões
        
        # Mobilidade = baseline - perda por isolamento - perda por restrição regional
        from src.config import BASELINE_MOBILITY, MOBILITY_ISOLATION, MOBILITY_REGIONAL_RESTRICTION
        
        mobility_loss_isolation = (n_isolated / len(sim.people)) * (BASELINE_MOBILITY - MOBILITY_ISOLATION)
        mobility_loss_regional = (n_restricted_region / len(sim.people)) * (BASELINE_MOBILITY - MOBILITY_REGIONAL_RESTRICTION)
        
        daily_mobility = BASELINE_MOBILITY - mobility_loss_isolation - mobility_loss_regional
        
        self.mobility_accumulated += daily_mobility
        self.history['mobility'].append(daily_mobility)
        
        # 2. Dados Espaciais (Novo)
        # Conta quantos infectados existem em cada zona HOJE para o Heatmap
        current_zones_data = []
        zones = self.sensor.person_zone
        infected = sim.people.infectious
        
        for z in range(5):
            count = np.count_nonzero((zones == z) & infected)
            current_zones_data.append(count)
            
        self.history['zones_infectious'].append(current_zones_data)