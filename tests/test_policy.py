"""Testes das correções do modelo (python -m pytest tests/)."""
import numpy as np
import covasim as cv

import src.config as cfg
from src.digital_twin import DigitalTwinPolicy
from src.simulation import run_scenario


def _sim(policy, beta=None, seed=42):
    pol = DigitalTwinPolicy(policy_type=policy, risk_threshold=0.7, capacity_limit=0.01)
    pars = dict(pop_size=cfg.POP_SIZE, pop_type='hybrid', n_days=cfg.DURATION,
                rand_seed=seed, verbose=0, interventions=pol)
    if beta:
        pars['beta'] = beta
    sim = cv.Sim(**pars)
    sim.run()
    return sim, sim.get_intervention(DigitalTwinPolicy)


def test_quarantine_is_finite():
    sim, pol = _sim('risk_targeted')
    # nenhum agente fica em quarentena depois do prazo
    assert (pol.quarantine_until <= sim.t + cfg.QUARANTINE_DAYS).all()
    # no fim da epidemia quase ninguém segue isolado (antes: ~2.900 agentes)
    assert pol.history['n_quarantined'][-1] < 0.02 * cfg.POP_SIZE


def test_lockdown_is_released():
    sim, pol = _sim('lockdown_global')
    q = np.array(pol.history['n_quarantined'])
    assert q.max() == cfg.POP_SIZE          # chega a fechar tudo
    assert q[-1] == 0                       # e reabre (antes: 9.999 no dia 364)
    assert pol.reversal_count >= 2


def test_hospital_occupancy_not_capped():
    r = run_scenario('no_action', 'x', seed=42)
    assert r['hospital_peak'] > 2.0         # antes era truncado em 2.0


def test_pdr_matches_quarantine_days():
    r = run_scenario('risk_targeted', 'x', seed=42)
    assert r['pdr_total'] == r['quarantine_days_per_agent'].sum()
