"""Planners. RolloutVoter: eject or skip by simulating the rest of the game from worlds
drawn from the belief. POMCPDetective: POMCP (Silver and Veness 2010) for movement and
the information actions, with the rollout voter at real meetings."""
import math
import time

from detective.baselines import BeliefPolicy, ContradictionCounter
from detective.game import Game, N_PLAYERS
from detective.map import NEIGHBORS, STEPS, ADMIN, SECURITY, CAFETERIA


def crew_left(alive, impostor):
    return sum(alive[i] for i in range(N_PLAYERS) if i != impostor)


class Surrogate(ContradictionCounter):
    """Rollout detective that stands in for the real one's future votes without running a
    filter: at each meeting it ejects the impostor with probability `catch`, a random living
    crewmate with probability `wrong`, and otherwise skips. The rates are the threshold
    voter's per meeting rates on held out seeds. It knows the impostor only to play
    those odds."""
    name = "surrogate"
    CATCH, WRONG = 0.153, 0.039

    def __init__(self, impostor):
        self.impostor = impostor

    def vote(self, meeting):
        super().vote(meeting)
        u = self.rng.random()
        if u < self.CATCH and self.impostor in meeting["living"]:
            return self.impostor
        crew = [j for j in meeting["living"] if j not in (0, self.impostor)]
        if u > 1 - self.WRONG and crew:
            return crew[int(self.rng.integers(len(crew)))]
        return None


def rollout_detective(kind, impostor):
    return Surrogate(impostor) if kind == "surrogate" else ContradictionCounter()


class RolloutVoter(BeliefPolicy):
    """At a meeting, for each option (skip, or eject one living suspect), draw the impostor
    from the posterior and play the rest of the game out with a cheap rollout detective.
    Ejecting the sampled impostor is an immediate crew win. The same impostor draws and game
    seeds are used for every option (common random numbers). Picks the option with the
    highest estimated crew win rate, skip on ties."""
    name = "rollout_vote"

    def __init__(self, rollouts=100, rollout="counter", **belief):
        super().__init__(**belief)
        self.rollouts, self.rollout = rollouts, rollout

    def reset(self, rng, cfg):
        super().reset(rng, cfg)
        self.cfg = {**cfg, "style": "base"}   # plan with the base impostor, never the true style
        self.values = []         # per meeting: {option: estimated crew win rate}
        self.seconds = []

    def option_values(self, p, meeting):
        t0 = time.perf_counter()
        living = meeting["living"]
        suspects = [j for j in living if j != 0]
        ks = self.rng.choice(N_PLAYERS, size=self.rollouts, p=p / p.sum())
        seeds = self.rng.integers(2 ** 31, size=self.rollouts)
        values = {}
        for opt in [None] + suspects:
            wins = 0
            for s, k in zip(seeds, ks):
                if opt == k:
                    wins += 1
                    continue
                alive = [i in living for i in range(N_PLAYERS)]
                if opt is not None:
                    alive[opt] = False
                if crew_left(alive, k) <= 1:
                    continue
                g = Game.resume(int(s), rollout_detective(self.rollout, int(k)), self.cfg,
                                int(k), alive, meeting["bar"], meeting["t"], True)
                g.play()
                wins += g.result == "crew"
            values[opt] = wins / self.rollouts
        self.seconds.append(time.perf_counter() - t0)
        return values

    def choose(self, p, meeting):
        values = self.option_values(p, meeting)
        self.values.append(values)
        best = None
        for opt, v in values.items():
            if v > values[best]:
                best = opt
        return best


class Oracle(ContradictionCounter):
    """Rollout detective that knows the impostor: task runner moves (or a scripted first
    action), ejects the impostor at the first meeting it is alive for. QMDP's rollouts use it,
    which is what 'uncertainty disappears after one step' means here."""
    name = "oracle"

    def __init__(self, impostor):
        self.impostor, self.next = impostor, None

    def act(self):
        if self.next is not None:
            a, self.next = self.next, None
            return a
        return super().act()

    def vote(self, meeting):
        super().vote(meeting)
        return self.impostor if self.impostor in meeting["living"] else None


class QMDPDetective(BeliefPolicy):
    """QMDP (Kochenderfer, Wheeler and Wray 2022, ch. 21): Q(b, a) = sum over worlds of
    b(s) Q(s, a), with Q(s, a) estimated by rollouts in which the detective knows the impostor
    from the next tick on. Moves, work, Admin and cameras are scored that way each tick, and
    votes the same way at meetings. Information has no value to it by construction."""
    name = "qmdp"

    def __init__(self, samples=60, info=True, **belief):
        super().__init__(**belief)
        self.samples, self.info = samples, info

    def reset(self, rng, cfg):
        super().reset(rng, cfg)
        self.cfg = {**cfg, "style": "base"}   # plan with the base impostor
        self.button_used = False
        self.bar = self.t = 0
        self.tick_seconds, self.seconds = [], []

    def observe(self, obs):
        super().observe(obs)
        self.bar, self.t = obs["bar"], obs["t"]

    def act(self):
        t0 = time.perf_counter()
        worlds = []
        for _ in range(self.samples):
            w = self.pf.sample_world(self.rng)
            w.update(bar=self.bar, t=self.t, button_used=self.button_used,
                     round_start=self.pf.round_start)
            w["pos"][0] = self.room
            worlds.append((w, int(self.rng.integers(2 ** 31))))
        best, best_q = None, -1.0
        # no button: the oracle would make any meeting a sure win, so QMDP pressed it on tick 1
        # in every game
        for a in legal_actions(self.room, True, self.info):
            q = 0.0
            for w, s in worlds:
                pol = Oracle(w["impostor"])
                g = Game.from_world(s, pol, self.cfg, w)
                pol.next = a
                g.play()
                q += g.result == "crew"
            if q > best_q:
                best, best_q = a, q
        if best == ("button",):
            self.button_used = True
        self.tick_seconds.append(time.perf_counter() - t0)
        return best

    def choose(self, p, meeting):
        t0 = time.perf_counter()
        living = meeting["living"]
        ks = self.rng.choice(N_PLAYERS, size=self.samples, p=p / p.sum())
        seeds = self.rng.integers(2 ** 31, size=self.samples)
        values = {}
        for opt in [None] + [j for j in living if j != 0]:
            wins = 0
            for s, k in zip(seeds, ks):
                if opt == k:
                    wins += 1
                    continue
                alive = [i in living for i in range(N_PLAYERS)]
                if opt is not None:
                    alive[opt] = False
                if crew_left(alive, k) <= 1:
                    continue
                g = Game.resume(int(s), Oracle(int(k)), self.cfg, int(k), alive,
                                meeting["bar"], meeting["t"], True)
                g.play()
                wins += g.result == "crew"
            values[opt] = wins
        self.seconds.append(time.perf_counter() - t0)
        best = None
        for opt, v in values.items():
            if v > values[best]:
                best = opt
        return best


def legal_actions(room, button_used, info=True):
    acts = [("move", n) for n in NEIGHBORS[room]] + [("work",)]
    if info and room == ADMIN:
        acts.append(("admin",))
    if info and room == SECURITY:
        acts.append(("cams",))
    if room == CAFETERIA and not button_used:
        acts.append(("button",))
    return acts


def obs_key(obs):
    cams = tuple(sorted((c, tuple(ids)) for c, ids in obs.get("cams", {}).items()))
    return (obs["room"], tuple(obs["others"]), tuple(obs["bodies"]), obs["meeting"],
            tuple(obs.get("admin", ())), cams)


class Scripted(Surrogate):
    """The detective inside a POMCP simulation: plays the action it is handed, otherwise
    moves like the task runner, and votes like the chosen rollout detective (the
    contradiction counter, or the surrogate)."""
    name = "scripted"

    def __init__(self, impostor, kind="counter"):
        super().__init__(impostor)
        self.kind = kind
        self.next = None
        self.obs = None

    def vote(self, meeting):
        if self.kind == "surrogate":
            return super().vote(meeting)
        return ContradictionCounter.vote(self, meeting)

    def observe(self, obs):
        super().observe(obs)
        self.obs = obs

    def act(self):
        if self.next is not None:
            a, self.next = self.next, None
            return a
        return super().act()


class POMCPDetective(RolloutVoter):
    """Each tick: run `sims` simulations from worlds drawn from the particle filter, grow a
    search tree over action and observation histories (UCB1 at action nodes), and take the
    most visited action. Below `depth` ticks a simulation is played out by the scripted
    detective (task runner moves, counter votes). The value is 1 for a crew win, else 0.
    Votes at real meetings come from the rollout voter with its own budget."""
    name = "pomcp"

    def __init__(self, sims=200, depth=8, c=1.0, info=True, rollouts=100, pref=0, **belief):
        """pref: preferred action prior (Silver and Veness 2010, 'preferred actions'): the
        action the task runner would take starts with `pref` visits at value 1, so the search
        leaves it only when the simulations clearly favour something else."""
        super().__init__(rollouts, **belief)
        self.sims, self.depth, self.c, self.info, self.pref = sims, depth, c, info, pref

    def preferred(self):
        """What the task runner would do now, without changing its state."""
        if self.target is None or self.room == self.target:
            return ("work",) if self.target is not None and self.worked < self.tps else None
        return ("move", STEPS[self.room][self.target][0])

    def reset(self, rng, cfg):
        super().reset(rng, cfg)
        self.button_used = False
        self.bar = self.t = 0
        self.my_work = 0             # the game's work counter for the detective
        self.tick_seconds = []

    def observe(self, obs):
        super().observe(obs)
        self.bar, self.t = obs["bar"], obs["t"]

    def vote(self, meeting):
        self.my_work = 0
        return super().vote(meeting)

    def act(self):
        t0 = time.perf_counter()
        root = {"n": 0, "a": {}}
        pref = self.preferred() if self.pref else None
        if pref is not None:
            root["a"] = {a: {"n": 0, "q": 0.0, "ch": {}}
                         for a in legal_actions(self.room, self.button_used, self.info)}
            root["a"][pref].update(n=self.pref, q=1.0)
            root["n"] = self.pref
        for _ in range(self.sims):
            w = self.pf.sample_world(self.rng)
            w.update(bar=self.bar, t=self.t, button_used=self.button_used,
                     round_start=self.pf.round_start)
            w["pos"][0] = self.room
            w["work"][0] = self.my_work
            pol = Scripted(w["impostor"], self.rollout)
            g = Game.from_world(int(self.rng.integers(2 ** 31)), pol, self.cfg, w)
            self._simulate(g, pol, root, 0)
        a = max(root["a"], key=lambda x: root["a"][x]["n"])
        if a == ("button",):
            self.button_used = True
        # keep the task runner's own state in step with what was actually done
        if a == ("work",) and self.room == self.target:
            self.worked += 1
        elif a[0] == "move":
            self.worked = 0
            if self.target is None or self.room == self.target:
                self._retarget()
        self.my_work = (self.my_work + 1) % self.tps if a == ("work",) else 0
        self.tick_seconds.append(time.perf_counter() - t0)
        return a

    @staticmethod
    def _value(g):
        return 1.0 if g.result == "crew" else 0.0

    def _simulate(self, g, pol, node, d):
        if g.result is not None:
            return self._value(g)
        if not g.alive[0] or d >= self.depth:
            g.play()
            return self._value(g)
        if not node["a"]:
            for a in legal_actions(g.pos[0], g.button_used, self.info):
                node["a"][a] = {"n": 0, "q": 0.0, "ch": {}}
            g.play()
            r = self._value(g)
            node["n"] += 1
            return r
        untried = [a for a, s in node["a"].items() if s["n"] == 0]
        if untried:
            a = untried[int(self.rng.integers(len(untried)))]
        else:
            logn = math.log(node["n"])
            a = max(node["a"], key=lambda x: node["a"][x]["q"]
                    + self.c * math.sqrt(logn / node["a"][x]["n"]))
        stats = node["a"][a]
        pol.next = a
        t_before = g.t
        g.step()
        if g.alive[0] and pol.obs is not None and pol.obs["t"] == g.t and g.t > t_before:
            key = obs_key(pol.obs)
        else:
            key = ("dead",)
        child = stats["ch"].setdefault(key, {"n": 0, "a": {}})
        r = self._simulate(g, pol, child, d + 1)
        node["n"] += 1
        stats["n"] += 1
        stats["q"] += (r - stats["q"]) / stats["n"]
        return r
