import numpy as np

from detective.belief import ExactFilter, ParticleFilter, bot_transition, start_distribution, N_STATES
from detective.game import Game, N_PLAYERS
from detective.map import CAFETERIA, N_ROOMS
from detective.policies import TaskRunner

KILLS_OFF = {"kill_cooldown": 10 ** 6, "bar_steps": 10 ** 6, "max_ticks": 60}


def test_transition_is_stochastic():
    T = bot_transition(3, 0.2)
    assert T.shape == (N_STATES, N_STATES)
    valid = np.array([s % 4 == 0 or (s // 4) // N_ROOMS == (s // 4) % N_ROOMS for s in range(N_STATES)])
    assert np.allclose(T.sum(1)[valid], 1.0)
    assert np.allclose(T.sum(1)[~valid], 0.0)
    assert np.allclose(T[valid][:, ~valid], 0.0)       # never enters an invalid state
    assert np.isclose(start_distribution().sum(), 1.0)


class Tracker(TaskRunner):
    """Task runner that feeds every observation to a list of filters and presses the
    button when back in Cafeteria after `press_at` ticks (kills off means no other meetings)."""
    name = "tracker"

    def __init__(self, filters, press_at=20):
        self.filters, self.press_at = filters, press_at
        self.snaps = []

    def reset(self, rng, cfg):
        super().reset(rng, cfg)
        for f in self.filters:
            f.reset(cfg)
        self.pressed = False

    def observe(self, obs):
        super().observe(obs)
        self.t = obs["t"]
        for f in self.filters:
            f.observe(obs)
        if obs["t"] > 0:
            self.snaps.append([f.room_marginals() for f in self.filters])

    def act(self):
        if not self.pressed and self.t >= self.press_at:
            if self.room == CAFETERIA:
                self.pressed = True
                return ("button",)
            self.target = CAFETERIA
            self.worked = self.tps
        return super().act()

    def vote(self, meeting):
        for f in self.filters:
            f.meeting(meeting)
        self.posts = [f.posterior() for f in self.filters]
        return super().vote(meeting)


def test_exact_filter_matches_truth_on_average():
    """With kills off, the exact room marginals should put real mass on the true rooms."""
    hits, n = 0.0, 0
    for s in range(20):
        ex = ExactFilter()
        g = Game(s, Tracker([ex]), KILLS_OFF)
        while g.result is None and g.t < 15:
            g.step()
            m = g.policy.snaps[-1][0]
            for j in range(1, N_PLAYERS):
                hits += m[j, g.pos[j]]
                n += 1
    assert hits / n > 0.25          # random guessing over 10 rooms would give 0.1


def test_particle_filter_matches_exact_with_kills_off():
    """With kills off and no Admin, the particle filter should agree with the
    exact filter on room marginals and on the identity posterior after the claims."""
    tv_rooms, tv_post, n_meet = [], [], 0
    for s in range(12):
        # exact_claims=False so the particles themselves score the claims
        ex, pf = ExactFilter(), ParticleFilter(n=4000, seed=s, exact_claims=False)
        pol = Tracker([ex, pf], press_at=12)
        g = Game(s, pol, KILLS_OFF)
        g.play()
        for snap in pol.snaps:
            me, mp = snap
            tv_rooms.append(0.5 * np.abs(me[1:] - mp[1:]).sum(1).mean())
        if hasattr(pol, "posts"):
            pe, pp = pol.posts
            tv_post.append(0.5 * np.abs(pe - pp).sum())
            n_meet += 1
    assert n_meet >= 5
    # Monte Carlo tolerances at 4,000 particles per block. At 8,000 the posterior gap
    # drops to about 0.013, so what is left is sampling noise, not bias.
    assert np.mean(tv_rooms) < 0.04, np.mean(tv_rooms)
    assert np.mean(tv_post) < 0.05, (np.mean(tv_post), tv_post)


def test_particle_filter_runs_with_kills_and_admin():
    from detective.map import ADMIN

    class AdminTracker(Tracker):
        def act(self):
            if self.room == ADMIN and self.t % 7 == 0:
                return ("admin",)
            return TaskRunner.act(self)

    for s in range(5):
        pf = ParticleFilter(n=300, seed=s)
        pol = AdminTracker([pf])
        g = Game(s, pol)
        g.play()
        p = pf.posterior()
        assert np.isclose(p.sum(), 1.0) and p[0] == 0.0 and (p >= 0).all()
