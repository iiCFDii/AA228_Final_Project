"""Impostor styles the detective does not model."""
from detective.game import Game, play, SHORT_COOLDOWN, N_PLAYERS
from detective.map import NEIGHBORS, DIST
from detective.policies import TaskRunner


def ticks(g):
    return {r["t"]: r for r in g.log if r["type"] == "tick"}


def test_short_cooldown_kills_earlier_and_policy_sees_base_value():
    base = [play(s, TaskRunner()) for s in range(300)]
    short = [play(s, TaskRunner(), {"style": "short_cooldown"}) for s in range(300)]
    first = lambda gs: sum(g.kills[0][0] for g in gs if g.kills) / sum(1 for g in gs if g.kills)
    assert first(short) < first(base)
    g = Game(0, TaskRunner(), {"style": "short_cooldown"})
    assert g.cooldown == SHORT_COOLDOWN and g.policy.tps == 3 and g.cfg["kill_cooldown"] == 5


def test_self_reporter_reports_its_own_kills_sometimes():
    own = n = 0
    for s in range(300):
        g = play(s, TaskRunner(), {"style": "self_report"}, log=True)
        for m in g.meetings:
            n += 1
            if m["caller"] == g.impostor:
                own += 1
                assert m["claims"][g.impostor] == m["body_room"]
    assert 0 < own < n


def test_belief_detectives_survive_the_self_reporter():
    """The self reporter breaks the 'a reporter is crew' rule. The filter must fall back to
    the living suspects instead of voting for a dead player."""
    import numpy as np
    from detective.baselines import ThresholdVoter
    for s in range(200_000, 200_060):
        pol = ThresholdVoter(0.6, n=100)
        g = play(s, pol, {"style": "self_report"})
        assert g.result is not None
        for t, p, j in pol.votes:
            assert np.isclose(p.sum(), 1.0) and np.isfinite(p).all()


def test_framer_kills_only_with_a_crewmate_next_door():
    k = 0
    for s in range(300):
        g = play(s, TaskRunner(), {"style": "framer"}, log=True)
        tk = ticks(g)
        for t, v, room in g.kills:
            r = tk[t]
            near = [j for j in range(N_PLAYERS) if j not in (g.impostor, v) and r["alive"][j]
                    and r["pos"][j] in NEIGHBORS[room]]
            assert near
            k += 1
        for m in g.meetings:
            r = tk[m["t"]]
            if m["body_room"] is None or DIST[r["pos"][g.impostor], m["body_room"]] > 1:
                if g.impostor in m["claims"]:
                    assert m["claims"][g.impostor] == r["pos"][g.impostor]
    assert k > 0
