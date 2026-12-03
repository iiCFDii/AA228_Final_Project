import numpy as np

from detective.game import Game, DEFAULTS, play
from detective.map import CAFETERIA
from detective.planners import RolloutVoter
from detective.policies import TaskRunner


def meeting(living, bar=10, t=20):
    return {"t": t, "bar": bar, "caller": 1, "body_room": CAFETERIA, "reported": [],
            "living": living, "claims": {j: CAFETERIA for j in living}}


def planner():
    pol = RolloutVoter(rollouts=60, n=100)
    pol.reset(np.random.default_rng(0), dict(DEFAULTS))
    return pol


def test_certain_belief_ejects_that_player():
    # two crewmates already dead and no tasks done, so skipping is risky
    # (with a full crew and a third of the bar done, skip also wins every rollout)
    pol = planner()
    p = np.zeros(7)
    p[3] = 1.0
    m = meeting([0, 1, 3, 4, 6], bar=0, t=20)
    v = pol.option_values(p, m)
    assert v[3] == 1.0 and v[None] < 1.0
    assert pol.choose(p, m) == 3


def test_uniform_belief_with_full_crew_skips():
    """With no evidence, ejecting a random player throws away a crewmate 5 times in 6."""
    pol = planner()
    p = np.r_[0.0, np.full(6, 1 / 6)]
    v = pol.option_values(p, meeting([0, 1, 2, 3, 4, 5, 6], bar=0, t=5))
    assert v[None] >= max(v[j] for j in range(1, 7)) - 0.1


def test_resume_matches_known_state():
    g = Game.resume(5, TaskRunner(), DEFAULTS, 4, [True, True, False, True, True, True, True], 12, 30, True)
    assert g.impostor == 4 and g.bar == 12 and g.t == 30 and g.target[2] is None
    assert all(p == CAFETERIA for p in g.pos) and g.cooldown == DEFAULTS["kill_cooldown"]
    g.play()
    assert g.result is not None and not g.alive[2]


def test_qmdp_votes_a_certain_impostor_and_plays_games():
    from detective.planners import QMDPDetective
    pol = QMDPDetective(samples=30, n=100)
    pol.reset(np.random.default_rng(0), dict(DEFAULTS))
    p = np.zeros(7)
    p[5] = 1.0
    assert pol.choose(p, meeting([0, 1, 3, 5, 6], bar=0, t=20)) == 5
    for s in range(2):
        g = play(s, QMDPDetective(samples=10, n=100))
        assert g.result is not None


def test_pomcp_plays_games_with_legal_actions():
    from detective.planners import POMCPDetective
    for s in range(2):
        g = play(s, POMCPDetective(sims=20, depth=4, rollouts=10, n=100))
        assert g.result is not None


def test_rollout_voter_plays_games():
    for s in range(3):
        pol = RolloutVoter(rollouts=20, n=100)
        g = play(s, pol)
        assert len(pol.values) == len([m for m in g.meetings if 0 in m["claims"]])
