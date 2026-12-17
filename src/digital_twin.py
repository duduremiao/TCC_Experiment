import covasim as cv
import numpy as np

class EdgeSensor:
    def __init__(self, n_people, sensitivity=0.7, specificity=0.9,
                 zone_assignment=None):
        self.sensitivity = sensitivity
        self.specificity = specificity

        # Zonas geográficas: usa distribuição urbana realista se fornecida,
        # caso contrário fallback uniforme (não deve ocorrer em produção)
        if zone_assignment is not None:
            self.person_zone = zone_assignment
        else:
            self.person_zone = np.random.randint(0, 5, n_people)
        
    def measure_signals(self, sim, hotspot_zones=[]):
        """
        Recebe 'hotspot_zones': lista de zonas perigosas identificadas pela Cloud.
        """
        n = len(sim.people)
        is_sick = sim.people.symptomatic
        # Pré-sintomáticos (exposed mas ainda sem sintomas): sinal secundário
        # de temperatura mais fraco. Melhora detecção quando β é alto e há
        # muitos infectados na fase exposed/assintomática (principal causa de
        # H1 não ser confirmada com β calibrado São Leopoldo).
        is_presymptomatic = sim.people.exposed & ~sim.people.symptomatic

        # 1. Sinais Vitais
        temps = np.random.normal(36.5, 0.3, n)
        temps[is_sick] += np.random.normal(2.0, 0.5, np.sum(is_sick))
        temps[is_presymptomatic] += np.random.normal(0.5, 0.3, np.sum(is_presymptomatic))
        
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
    def __init__(self, policy_type, risk_threshold=0.7, capacity_limit=0.01,
                 seasonality_factor=1.0, adherence_rate=1.0, response_delay_days=0,
                 zone_assignment=None, reported_zone_assignment=None):
        super().__init__()
        self.reported_zone_assignment = reported_zone_assignment
        self.policy_type = policy_type
        self.risk_threshold = risk_threshold
        self.capacity_limit = capacity_limit
        self.sensor = None
        self.n_people = None
        self.zone_assignment = zone_assignment  # distribuição urbana (UrbanGeography)
        
        # ←  NOVO: Cenários Contrafactuais (Nível 2)
        self.seasonality_factor = seasonality_factor  # 0.8 = inverno (-20% mobilidade)
        self.adherence_rate = adherence_rate  # 0.7 = 70% aderem a medidas
        self.response_delay_days = response_delay_days  # Atraso em dias
        
        # Atributos existentes
        self.pdr_accumulated = 0.0
        self.mobility_accumulated = 0.0
        self.data_sent_cloud = 0
        self.data_sent_edge = 0
        self.isolated_people = set()
        
        # ← NOVO: Histórico estendido (Nível 2)
        self.history = {
            'pdr': [],
            'mobility': [],
            'zones_infectious': [],
            'hospital_occupancy': [],  # Ocupação hospitalar simulada
            'days_in_hotspot_critical': [],  # Dias em >5% infectados por zona
            'policy_reversals': [],  # Mudanças de estado lockdown ON/OFF
        }
        
        # ← NOVO: Rastreamento de state para reversals
        self.last_lockdown_state = False
        self.reversal_count = 0

    def initialize(self, sim):
        super().initialize(sim)
        self.n_people = len(sim.people)
        self.sensor = EdgeSensor(
            self.n_people,
            zone_assignment=self.zone_assignment   # zona verdadeira de cada agente
        )
        # Zona reportada pelo GPS (pode conter erro); usada pela borda e pela nuvem
        self.reported_zone = (self.reported_zone_assignment
                              if self.reported_zone_assignment is not None
                              else self.sensor.person_zone)
        self.quarantine_until = np.full(self.n_people, -1)
        self.prev_high_risk = np.zeros(self.n_people, dtype=bool)
        self.lockdown_on = False
        self.lockdown_until = -1
        self.history['n_quarantined'] = []
        self.quarantine_days_per_agent = np.zeros(self.n_people)

    def apply(self, sim):
        from src.config import (BASELINE_MOBILITY, MOBILITY_ISOLATION,
                                QUARANTINE_DAYS, HOTSPOT_THRESHOLD,
                                HOSPITALIZATION_RATE, HOSPITAL_CAPACITY_RATE)
        t = sim.t
        if t < self.response_delay_days:
            return

        # 1. Cloud Intelligence: hotspots a partir dos agentes de ALTO RISCO
        #    reportados pela borda no dia anterior (não usa o estado real de infecção)
        hotspot_zones = []
        if self.policy_type == 'risk_targeted':
            for z in range(5):
                in_zone = self.reported_zone == z
                if in_zone.any() and self.prev_high_risk[in_zone].mean() > HOTSPOT_THRESHOLD:
                    hotspot_zones.append(z)

        # 2. Edge Computing: score de risco (zona reportada pelo GPS)
        true_zone = self.sensor.person_zone
        self.sensor.person_zone = self.reported_zone
        risk_scores = self.sensor.measure_signals(sim, hotspot_zones=hotspot_zones)
        self.sensor.person_zone = true_zone

        if self.adherence_rate < 1.0:
            non_adherent = np.random.random(len(risk_scores)) > self.adherence_rate
            risk_scores[non_adherent] *= 0.5

        vol = self.sensor.calculate_data_volume(
            self.n_people, policy_type=self.policy_type, hotspot_zones=hotspot_zones)
        self.data_sent_cloud += vol['cloud_bytes']
        self.data_sent_edge += vol['edge_bytes']

        # 3. Decisão (com duração finita)
        q = sim.people.quarantined
        if self.policy_type == 'lockdown_global':
            share = np.count_nonzero(sim.people.symptomatic) / self.n_people
            if share > self.capacity_limit / self.seasonality_factor:
                self.lockdown_until = t + QUARANTINE_DAYS   # mínimo de 14 dias, renovado
            active = self.lockdown_until > t   # liberado 14 dias após o último dia acima do gatilho
            if active != self.lockdown_on:
                self.reversal_count += 1
            self.lockdown_on = active
            q[:] = active
        elif self.policy_type == 'risk_targeted':
            high = risk_scores > self.risk_threshold
            self.prev_high_risk = high
            self.quarantine_until[high] = t + QUARANTINE_DAYS   # renova enquanto em risco
            q[:] = self.quarantine_until > t
            state = bool(high.any())
            if state != self.last_lockdown_state:
                self.reversal_count += 1
            self.last_lockdown_state = state

        # --- COLETA DE DADOS ---
        n_isolated = int(np.count_nonzero(q))
        self.quarantine_days_per_agent += q
        self.pdr_accumulated += n_isolated
        self.history['pdr'].append(n_isolated)
        self.history['n_quarantined'].append(n_isolated)

        mob = BASELINE_MOBILITY * self.seasonality_factor \
            - (n_isolated / self.n_people) * (BASELINE_MOBILITY - MOBILITY_ISOLATION)
        mob = max(0.0, mob)
        self.mobility_accumulated += mob
        self.history['mobility'].append(mob)

        infected = sim.people.infectious
        zones_data = [int(np.count_nonzero((true_zone == z) & infected)) for z in range(5)]
        self.history['zones_infectious'].append(zones_data)

        # Ocupação hospitalar (sem teto)
        capacity = self.n_people * HOSPITAL_CAPACITY_RATE
        occ = np.count_nonzero(infected) * HOSPITALIZATION_RATE / capacity
        self.history['hospital_occupancy'].append(float(occ))

        crit = 0
        for z in range(5):
            tot = np.count_nonzero(true_zone == z)
            if tot and zones_data[z] / tot > 0.05:
                crit += 1
        self.history['days_in_hotspot_critical'].append(crit)
        self.history['policy_reversals'].append(self.reversal_count)
