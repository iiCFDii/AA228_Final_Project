import numpy as np

from detective.baselines import BeliefPolicy
from detective.game import play
from viewer.sus_meter import SusMeter


class Recorder(BeliefPolicy):
    """The detective's own belief policy, writing what it sees as sus meter lines."""
    def reset(self, rng, cfg):
        super().reset(rng, cfg)
        self.lines, self.posts, self.dead = [], [], set()

    def observe(self, obs):
        super().observe(obs)
        if obs["t"] > 0:
            body = " body " + " ".join(map(str, obs["bodies"])) if obs["bodies"] else ""
            self.lines.append(f"tick {obs['room']} " + " ".join(map(str, obs["others"])) + body)

    def vote(self, meeting):
        j = super().vote(meeting)
        self.dead |= set(range(7)) - set(meeting["living"])
        where = "button" if meeting["body_room"] is None else str(meeting["body_room"])
        found = " found " + " ".join(map(str, meeting["reported"])) if meeting["reported"] else ""
        claims = " ".join(f"{p}={r}" for p, r in meeting["claims"].items() if p)
        dead = " dead " + " ".join(map(str, sorted(self.dead))) if self.dead else ""
        self.lines.append(f"meeting {where} by {meeting['caller']}{found} claims {claims}{dead}")
        self.lines.append("skip" if j is None else f"eject {j}")
        self.posts.append(self.pf.posterior())
        return j


def test_sus_meter_reproduces_the_detectives_belief():
    """Fed the same sightings and claims, the sus meter gives the same posterior as the
    detective's filter, up to Monte Carlo noise (the two use different random draws)."""
    tvs = []
    for s in range(200_000, 200_012):
        pol = Recorder()
        play(s, pol)
        if not pol.posts:
            continue
        m = SusMeter(seed=s)
        out = []
        for line in pol.lines:
            m.line(line)
            if line.startswith("meeting"):
                out.append(m.pf.posterior())
        assert len(out) == len(pol.posts)
        for a, b in zip(out, pol.posts):
            assert np.isclose(a.sum(), 1.0) and a[0] == 0
            assert set(np.flatnonzero(a)) == set(np.flatnonzero(b))   # same living suspects
            tvs.append(0.5 * np.abs(a - b).sum())
    # two independent filters on identical input differ by about 0.1 TV at 500 particles per
    # block, so this checks for a systematic difference, not noise
    assert len(tvs) >= 10 and np.mean(tvs) < 0.2, (np.mean(tvs), tvs)


def test_eject_removes_the_player():
    m = SusMeter()
    m.line("tick cafeteria")
    m.line("meeting button claims 1=medbay 2=admin 3=storage 4=upper_engine 5=weapons 6=cafeteria")
    m.line("eject 4")
    assert m.pf.posterior()[4] == 0 and 4 not in m.living
