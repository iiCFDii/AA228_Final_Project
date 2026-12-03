"""The simplified Among Us game. Player 0 is the detective."""
import json
import numpy as np

from detective.map import (N_ROOMS, NEIGHBORS, STEPS, DIST, CAFETERIA, SECURITY, ADMIN,
                           CAMERA_ROOMS)

N_PLAYERS = 7
DETECTIVE = 0
POLICY_SEED_OFFSET = 1_000_003

DEFAULTS = dict(bar_steps=33, ticks_per_step=3, kill_cooldown=5,
                p_random_step=0.2, max_ticks=300, dead_vote="skip", style="base")

# Impostor styles the detective does not model. The policies only ever
# see the base rules, so these test robustness.
SHORT_COOLDOWN = 2
SELF_REPORT_P = 0.5


def lie_options(room, det_room, elapsed):
    """Rooms the base impostor may claim when it is really in `room`:
    a neighbor of its room, not the detective's room (it would have been seen), and reachable
    from Cafeteria in the ticks since the last meeting. An empty list means it tells the
    truth, which it also does when the detective can see it."""
    if room == det_room:
        return []
    return [r for r in NEIGHBORS[room] if r != det_room and DIST[CAFETERIA, r] <= elapsed]


def claim_matrix(det_room, elapsed):
    """L[r, c] = P(base impostor in room r claims room c)."""
    L = np.zeros((N_ROOMS, N_ROOMS))
    for r in range(N_ROOMS):
        opts = lie_options(r, det_room, elapsed)
        if opts:
            L[r, opts] = 1.0 / len(opts)
        else:
            L[r, r] = 1.0
    return L


class Game:
    def __init__(self, seed, policy, config=None, log=False):
        self.cfg = {**DEFAULTS, **(config or {})}
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.policy = policy
        self._setup(int(self.rng.integers(1, N_PLAYERS)), [True] * N_PLAYERS, 0, 0, False, log)

    @classmethod
    def resume(cls, seed, policy, config, impostor, alive, bar, t, button_used):
        """A game picked up right after a meeting: everyone in Cafeteria, cooldown reset,
        fresh bot targets. The planners use it for rollouts."""
        g = cls.__new__(cls)
        g.cfg = {**DEFAULTS, **(config or {})}
        g.seed = seed
        g.rng = np.random.default_rng(seed)
        g.policy = policy
        g._setup(impostor, list(alive), bar, t, button_used, False)
        return g

    @classmethod
    def from_world(cls, seed, policy, config, w):
        """A game started from a full hidden world (one particle), for POMCP simulations.
        w has impostor, pos, alive, target, work, done, cooldown, bodies, fleeing, bar, t,
        button_used. The policy is reset and given an observation of that world."""
        g = cls.__new__(cls)
        g.cfg = {**DEFAULTS, **(config or {})}
        g.seed = seed
        g.rng = np.random.default_rng(seed)
        g.policy = policy
        g.impostor = w["impostor"]
        g.pos, g.alive = list(w["pos"]), list(w["alive"])
        g.target, g.work, g.done = list(w["target"]), list(w["work"]), list(w["done"])
        g.cooldown, g.bodies, g.fleeing = w["cooldown"], list(w["bodies"]), w["fleeing"]
        g.bar, g.t, g.button_used = w["bar"], w["t"], w["button_used"]
        g.round_start = w["round_start"]
        g.result = g.reason = None
        g.meetings, g.kills, g.log = [], [], None
        policy.reset(np.random.default_rng(seed + POLICY_SEED_OFFSET), g.cfg)
        policy.observe(g._observe(None))
        return g

    @property
    def kc(self):
        """The real kill cooldown (the detective is always told the base value)."""
        return SHORT_COOLDOWN if self.cfg["style"] == "short_cooldown" else self.cfg["kill_cooldown"]

    def _setup(self, impostor, alive, bar, t, button_used, log):
        self.impostor = impostor
        self.pos = [CAFETERIA] * N_PLAYERS
        self.alive = alive
        self.bar = bar
        self.work = [0] * N_PLAYERS
        self.done = [False] * N_PLAYERS      # bot finished its work at the current target
        self.target = [None] * N_PLAYERS
        for i in range(1, N_PLAYERS):
            if alive[i]:
                self.target[i] = self._new_target(CAFETERIA)
        self.cooldown = self.kc
        self.bodies = []                     # (room, player) not yet reported
        self.fleeing = False                 # impostor moves to a random neighbor after a kill
        self.button_used = button_used
        self.t = t
        self.round_start = t                 # tick of the last meeting (or game start)
        self.result = self.reason = None
        self.meetings = []
        self.kills = []

        self.log = [] if log else None
        if log:
            self.log.append({"type": "header", "seed": self.seed, "config": self.cfg,
                             "impostor": self.impostor, "policy": self.policy.name})
        self.policy.reset(np.random.default_rng(self.seed + POLICY_SEED_OFFSET), self.cfg)
        self.policy.observe(self._observe(None))

    # ---- helpers -------------------------------------------------------

    def _choice(self, options):
        return options[0] if len(options) == 1 else options[int(self.rng.integers(len(options)))]

    def _new_target(self, room):
        r = int(self.rng.integers(N_ROOMS - 1))
        return r if r < room else r + 1

    def crew_alive(self):
        return sum(self.alive[i] for i in range(N_PLAYERS) if i != self.impostor)

    def _bot_action(self, i):
        p = self.pos[i]
        if i == self.impostor and self.fleeing:
            self.fleeing = False
            nxt = self._choice(NEIGHBORS[p])
            self.target[i] = self._new_target(nxt)
            self.done[i] = False
            return ("move", nxt)
        if p == self.target[i]:
            if not self.done[i]:
                return ("work",)
            self.target[i] = self._new_target(p)
            self.done[i] = False
        if self.rng.random() < self.cfg["p_random_step"]:
            return ("move", self._choice(NEIGHBORS[p]))
        return ("move", self._choice(STEPS[p][self.target[i]]))

    def _check_detective_action(self, a):
        p = self.pos[DETECTIVE]
        ok = False
        if isinstance(a, tuple) and len(a) == 2 and a[0] == "move":
            r = a[1]
            if isinstance(r, (int, np.integer)) and not isinstance(r, bool) and int(r) in NEIGHBORS[p]:
                a, ok = ("move", int(r)), True
        elif isinstance(a, tuple):
            ok = a == ("work",) or (a == ("admin",) and p == ADMIN) \
                or (a == ("cams",) and p == SECURITY) \
                or (a == ("button",) and p == CAFETERIA and not self.button_used)
        if not ok:
            raise ValueError(f"illegal detective action {a!r} in room {p}")
        return a

    def _observe(self, action):
        p = self.pos[DETECTIVE]
        obs = {"t": self.t, "room": p, "bar": self.bar,
               "others": [j for j in range(1, N_PLAYERS) if self.alive[j] and self.pos[j] == p],
               "bodies": [v for r, v in self.bodies if r == p]}
        if action is not None and action[0] == "admin":
            counts = [0] * N_ROOMS
            for j in range(N_PLAYERS):
                if self.alive[j]:
                    counts[self.pos[j]] += 1
            obs["admin"] = counts
        if action is not None and action[0] == "cams":
            obs["cams"] = {r: [j for j in range(N_PLAYERS) if self.alive[j] and self.pos[j] == r]
                           for r in CAMERA_ROOMS}
        return obs

    # ---- one tick ----------------------------------------

    def step(self):
        cfg, imp = self.cfg, self.impostor
        self.t += 1
        events = []

        # 1. decide
        actions = [None] * N_PLAYERS
        if self.alive[DETECTIVE]:
            a = self._check_detective_action(self.policy.act())
            actions[DETECTIVE] = a
            if a[0] == "button":
                self.button_used = True
        for i in range(1, N_PLAYERS):
            if self.alive[i]:
                actions[i] = self._bot_action(i)

        # 2. move (any action other than work resets the work counter)
        for i, a in enumerate(actions):
            if a is None:
                continue
            if a[0] == "move":
                self.pos[i] = a[1]
            if a[0] != "work":
                self.work[i] = 0

        # 3. work
        for i, a in enumerate(actions):
            if a is not None and a[0] == "work":
                self.work[i] += 1
                if self.work[i] == cfg["ticks_per_step"]:
                    self.work[i] = 0
                    self.done[i] = True
                    if i != imp:
                        self.bar += 1
        ended = ("crew", "tasks") if self.bar >= cfg["bar_steps"] else None

        # 4. kill
        killed = False
        if ended is None:
            if self.cooldown == 0:
                ip = self.pos[imp]
                here = [j for j in range(N_PLAYERS)
                        if j != imp and self.alive[j] and self.pos[j] == ip]
                if len(here) == 1 and cfg["style"] == "framer":
                    # the framer only kills when another crewmate is one room away
                    here = here if any(self.alive[j] and j not in (imp, here[0])
                                       and self.pos[j] in NEIGHBORS[ip]
                                       for j in range(N_PLAYERS)) else []
                if len(here) == 1:
                    v = here[0]
                    self.alive[v] = False
                    self.bodies.append((ip, v))
                    self.kills.append((self.t, v, ip))
                    events.append({"kill": v, "room": ip})
                    self.cooldown = self.kc
                    self.fleeing = True
                    killed = True
                    if self.crew_alive() <= 1:
                        ended = ("impostor", "kills")
            else:
                self.cooldown -= 1

        # 5. discover: lowest id living crewmate standing with a body reports. A button press
        # counts only if the detective survived the kill step; it is used up either way.
        caller, button = None, False
        if ended is None and killed and cfg["style"] == "self_report" \
                and self.rng.random() < SELF_REPORT_P:
            caller = imp
            self.fleeing = False
            events.append({"report": imp, "room": self.pos[imp]})
        if ended is None and caller is None:
            body_rooms = {r for r, _ in self.bodies}
            for i in range(N_PLAYERS):
                if self.alive[i] and i != imp and self.pos[i] in body_rooms:
                    caller = i
                    events.append({"report": i, "room": self.pos[i]})
                    break
            if caller is None and self.alive[DETECTIVE] and actions[DETECTIVE][0] == "button":
                caller, button = DETECTIVE, True
                events.append({"button": DETECTIVE})

        # 6. observe (positions before any meeting teleport)
        obs = None
        if self.alive[DETECTIVE]:
            obs = self._observe(actions[DETECTIVE])
            obs["meeting"] = caller is not None
            self.policy.observe(obs)
        if self.log is not None:
            belief = getattr(self.policy, "belief", None)
            self.log.append({"type": "tick", "t": self.t, "pos": list(self.pos),
                             "alive": list(self.alive), "bar": self.bar,
                             "cooldown": self.cooldown,
                             "bodies": [list(b) for b in self.bodies],
                             "det_action": list(actions[DETECTIVE]) if actions[DETECTIVE] else None,
                             "det_obs": obs, "events": events,
                             "belief": belief() if belief else None})

        # 7. meeting, then win checks
        if caller is not None:
            ended = self._meeting(caller, button)
        if ended is not None:
            self._end(*ended)
        elif self.t >= cfg["max_ticks"]:
            self._end("timeout", "timeout")

    # ---- meetings ----------------------------------------

    def _meeting(self, caller, button=False):
        imp = self.impostor
        reported = [] if button else [v for r, v in self.bodies if r == self.pos[caller]]
        body_room = None if button else self.pos[caller]
        living = [i for i in range(N_PLAYERS) if self.alive[i]]
        claims = {i: self.pos[i] for i in living}
        det_room = self.pos[DETECTIVE] if self.alive[DETECTIVE] else None
        opts = lie_options(self.pos[imp], det_room, self.t - self.round_start)
        style = self.cfg["style"]
        if style == "self_report" and caller == imp:
            opts = []                        # it reported from the body room, so it says so
        if style == "framer" and (body_room is None or DIST[self.pos[imp], body_room] > 1):
            opts = []                        # tells the truth unless it is near the body
        if opts:
            claims[imp] = self._choice(opts)
        info = {"t": self.t, "bar": self.bar, "caller": caller, "body_room": body_room,
                "reported": list(reported), "living": list(living), "claims": dict(claims)}

        if self.alive[DETECTIVE]:
            j = self.policy.vote(info)
            if j is not None:
                if isinstance(j, bool) or int(j) != j:
                    raise ValueError(f"illegal vote {j}")
                j = int(j)
                if j == DETECTIVE or j not in living:
                    raise ValueError(f"illegal vote {j}")
        elif self.cfg["dead_vote"] == "crowd":
            j = self._crowd_vote(claims)
        else:
            j = None
        if j is not None:
            self.alive[j] = False

        rec = {"type": "meeting", "t": self.t, "caller": caller, "button": button,
               "body_room": body_room, "reported": reported, "claims": claims, "decision": "skip" if j is None else f"eject {j}",
               "ejected": j}
        self.meetings.append(rec)
        if self.log is not None:
            self.log.append(rec)

        # everyone back to Cafeteria, fresh targets, cooldown reset
        self.bodies = []
        for i in range(N_PLAYERS):
            self.pos[i] = CAFETERIA
            self.work[i] = 0
            self.done[i] = False
        for i in range(1, N_PLAYERS):
            if self.alive[i]:
                self.target[i] = self._new_target(CAFETERIA)
        self.cooldown = self.kc
        self.fleeing = False
        self.round_start = self.t

        if j == imp:
            return ("crew", "ejected")
        if self.crew_alive() <= 1:
            return ("impostor", "kills")
        return None

    def _crowd_vote(self, claims):
        """Bots alone: eject the claimant contradicted most by truthful bots, skip on tie or zero."""
        imp = self.impostor
        counts = {c: 0 for c in claims}
        for c, room in claims.items():
            if self.pos[c] == room:
                continue
            for b in claims:
                if b != c and b != imp and self.pos[b] == room:
                    counts[c] += 1
        best = max(counts.values())
        top = [c for c, n in counts.items() if n == best]
        return top[0] if best > 0 and len(top) == 1 else None

    # ---- end -----------------------------------------------------------

    def _end(self, result, reason):
        self.result, self.reason = result, reason
        if self.log is not None:
            self.log.append({"type": "end", "result": result, "reason": reason, "ticks": self.t})

    def play(self):
        while self.result is None:
            self.step()
        return self.summary()

    def summary(self):
        ejected = [m["ejected"] for m in self.meetings if m["ejected"] is not None]
        return {"seed": self.seed, "impostor": self.impostor, "result": self.result,
                "reason": self.reason, "ticks": self.t, "bar": self.bar,
                "kills": len(self.kills), "meetings": len(self.meetings),
                "correct_ejections": sum(j == self.impostor for j in ejected),
                "wrong_ejections": sum(j != self.impostor for j in ejected),
                "detective_alive": self.alive[DETECTIVE]}

    def write_log(self, path):
        with open(path, "w") as f:
            for rec in self.log:
                f.write(json.dumps(rec) + "\n")


def play(seed, policy, config=None, log=False):
    g = Game(seed, policy, config, log)
    g.play()
    return g
