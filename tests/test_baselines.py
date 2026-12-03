import numpy as np

from detective.baselines import BeliefPolicy, ContradictionCounter, ThresholdVoter
from detective.game import play


def test_counter_never_ejects_a_crewmate():
    """Crewmates never lie, so a contradiction always points at the impostor."""
    ejections = 0
    for s in range(300):
        g = play(s, ContradictionCounter())
        assert g.summary()["wrong_ejections"] == 0
        ejections += g.summary()["correct_ejections"]
    assert ejections > 0


def test_threshold_voter_runs_and_records_posteriors():
    for s in range(10):
        pol = ThresholdVoter(0.8, n=200)
        g = play(s, pol, log=True)
        for t, p, j in pol.votes:
            assert np.isclose(p.sum(), 1.0) and p[0] == 0.0
            assert j is None or p[j] >= 0.8
        beliefs = [r["belief"] for r in g.log if r["type"] == "tick"]
        assert all(b is None or np.isclose(sum(b), 1.0) for b in beliefs)


def test_belief_finds_the_impostor_more_often_than_chance():
    hits = chance = n = 0
    for s in range(100):
        pol = BeliefPolicy(n=300)
        g = play(s, pol)
        for t, p, j in pol.votes:
            hits += int(np.argmax(p)) == g.impostor
            chance += 1 / (p > 0).sum()       # guessing among the living suspects
            n += 1
    assert n > 50 and hits > 1.3 * chance, (hits, chance, n)
