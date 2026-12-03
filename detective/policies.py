"""Simple detective policies used to run games before the belief exists.

A policy has reset(rng, cfg), observe(obs), act() and vote(meeting).
After vote() returns, everyone is in Cafeteria.
"""
from detective.map import N_ROOMS, NEIGHBORS, STEPS, CAFETERIA


class RandomWalker:
    """Works or moves to a random neighbor with equal chance, always skips."""
    name = "random"

    def reset(self, rng, cfg):
        self.rng = rng

    def observe(self, obs):
        self.room = obs["room"]

    def act(self):
        if self.rng.random() < 0.5:
            return ("work",)
        nb = NEIGHBORS[self.room]
        return ("move", nb[int(self.rng.integers(len(nb)))])

    def vote(self, meeting):
        self.room = CAFETERIA
        return None


class TaskRunner:
    """Walks to random rooms and does tasks like a crew bot. Always skips, since a kill
    needs the victim alone, so the detective never sees one happen."""
    name = "task_runner"

    def reset(self, rng, cfg):
        self.rng = rng
        self.tps = cfg["ticks_per_step"]
        self.target = None

    def observe(self, obs):
        self.room = obs["room"]
        if self.target is None:
            self._retarget()

    def _retarget(self):
        r = int(self.rng.integers(N_ROOMS - 1))
        self.target = r if r < self.room else r + 1
        self.worked = 0

    def act(self):
        if self.room == self.target:
            if self.worked < self.tps:
                self.worked += 1
                return ("work",)
            self._retarget()
        steps = STEPS[self.room][self.target]
        return ("move", steps[int(self.rng.integers(len(steps)))])

    def vote(self, meeting):
        self.room = CAFETERIA
        self._retarget()
        return None
