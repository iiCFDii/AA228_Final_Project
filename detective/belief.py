"""The detective's belief over who the impostor is and where everyone stands.

ExactFilter: per player forward algorithm, exact when kills are off and Admin is never read.
ParticleFilter: the general filter, one block of particles per impostor
hypothesis, used by the real policies.

Both share one interface:
    reset(cfg)            start of game
    observe(obs)          every tick the detective is alive (obs from Game._observe)
    meeting(info)         claims at a meeting, called from the policy's vote()
    after_vote(j)         the detective's call; j ejected (game went on, so j was crew) or None
    posterior()           length 7 array, P(player k is the impostor), 0 for the detective
"""
import numpy as np

from detective.game import claim_matrix
from detective.map import N_ROOMS, NEIGHBORS, STEPS, CAFETERIA

N = 7
DEG = np.array([len(n) for n in NEIGHBORS])
ADJ = np.zeros((N_ROOMS, N_ROOMS), dtype=bool)
for _a in range(N_ROOMS):
    ADJ[_a, list(NEIGHBORS[_a])] = True

# padded lookup tables for vectorized moves
NB_PAD = np.zeros((N_ROOMS, DEG.max()), dtype=int)
for _a in range(N_ROOMS):
    NB_PAD[_a, :DEG[_a]] = NEIGHBORS[_a]
N_STEPS = np.array([[len(STEPS[a][b]) for b in range(N_ROOMS)] for a in range(N_ROOMS)])
STEP_PAD = np.zeros((N_ROOMS, N_ROOMS, max(1, N_STEPS.max())), dtype=int)
for _a in range(N_ROOMS):
    for _b in range(N_ROOMS):
        STEP_PAD[_a, _b, :N_STEPS[_a, _b]] = STEPS[_a][_b]


# ---------------------------------------------------------------------------
# exact per player filter
# ---------------------------------------------------------------------------

def _sidx(r, g, w):
    return (r * N_ROOMS + g) * 4 + w


N_STATES = N_ROOMS * N_ROOMS * 4
STATE_ROOM = np.array([s // 4 // N_ROOMS for s in range(N_STATES)])


def bot_transition(tps, p_rand):
    """Transition matrix over (room, target, work done) for one bot with kills off.
    w = tps means the bot finished its task at the target (the game's done flag)."""
    assert tps == 3, "state encoding assumes 3 ticks per step"
    T = np.zeros((N_STATES, N_STATES))

    def move(s, r, g, p):
        for n in NEIGHBORS[r]:
            T[s, _sidx(n, g, 0)] += p * p_rand / DEG[r]
        for n in STEPS[r][g]:
            T[s, _sidx(n, g, 0)] += p * (1 - p_rand) / len(STEPS[r][g])

    for r in range(N_ROOMS):
        for g in range(N_ROOMS):
            if r != g:
                move(_sidx(r, g, 0), r, g, 1.0)
                continue
            for w in range(tps):
                T[_sidx(r, g, w), _sidx(r, g, w + 1)] = 1.0
            s = _sidx(r, g, tps)
            for g2 in range(N_ROOMS):
                if g2 != r:
                    move(s, r, g2, 1.0 / (N_ROOMS - 1))
    return T


def start_distribution():
    a = np.zeros(N_STATES)
    for g in range(N_ROOMS):
        if g != CAFETERIA:
            a[_sidx(CAFETERIA, g, 0)] = 1.0 / (N_ROOMS - 1)
    return a


def forward_step(alpha, T, obs, players):
    """One tick of the per player forward algorithm (no kills, no Admin): predict with T,
    then keep only states consistent with the detective's room and camera sightings.
    If a player's sightings rule out every state (a model mismatch), its vector is only
    predicted, not conditioned."""
    room = obs["room"]
    lik_in = STATE_ROOM == room
    for j in players:
        a = alpha[j] @ T
        b = a * (lik_in if j in obs["others"] else ~lik_in)
        for c, ids in obs.get("cams", {}).items():
            b *= (STATE_ROOM == c) if j in ids else (STATE_ROOM != c)
        alpha[j] = b / b.sum() if b.sum() > 0 else a / a.sum()


def room_marginals_of(alpha):
    m = np.zeros((N, N_ROOMS))
    for j in range(1, N):
        np.add.at(m[j], STATE_ROOM, alpha[j])
    return m


def claim_likelihoods(alpha, claims, L, floor=0.0):
    """Per player P(claim | crew) and P(claim | impostor) from forward vectors."""
    m = room_marginals_of(alpha)
    crew, imp = np.ones(N), np.ones(N)
    for j, c in claims.items():
        if j:
            crew[j] = m[j, c] + floor
            imp[j] = m[j] @ L[:, c] + floor
    return crew, imp


class ExactFilter:
    """Kills off, Admin unread: players move independently, so each gets its own forward
    vector and the identity posterior comes from the claims alone."""

    def reset(self, cfg):
        self.T = bot_transition(cfg["ticks_per_step"], cfg["p_random_step"])
        self.alpha = np.tile(start_distribution(), (N, 1))
        self.alive = np.ones(N, dtype=bool)
        self.p = np.r_[0.0, np.full(N - 1, 1.0 / (N - 1))]
        self.round_start = 0

    def observe(self, obs):
        if obs["t"] == 0:
            return
        if "admin" in obs:
            raise ValueError("ExactFilter is only exact when Admin is never read")
        forward_step(self.alpha, self.T, obs, [j for j in range(1, N) if self.alive[j]])

    def room_marginals(self):
        return room_marginals_of(self.alpha)

    def meeting(self, info):
        living = set(info["living"])
        L = claim_matrix(info["claims"][0], info["t"] - self.round_start)
        crew, imp = claim_likelihoods(self.alpha, info["claims"], L)
        lr = np.ones(N)
        for j in info["claims"]:
            if j:
                lr[j] = imp[j] / crew[j] if crew[j] > 0 else np.inf
        p = self.p.copy()
        cleared = {info["caller"]} if info["body_room"] is not None else set()  # a bot reporter is crew
        for j in range(1, N):
            if j not in living or j in cleared:
                p[j] = 0.0
            elif np.isinf(lr[j]):
                p = np.zeros(N)
                p[j] = 1.0
                break
            else:
                p[j] *= lr[j]
        alive = np.zeros(N, dtype=bool)
        alive[list(living)] = True
        self.p = p / p.sum() if p.sum() > 0 else fallback(alive, info)
        self.alive[:] = False
        self.alive[list(living)] = True
        self.alpha = np.tile(start_distribution(), (N, 1))
        self.round_start = info["t"]

    def after_vote(self, j):
        if j is not None:
            self.alive[j] = False
            self.p[j] = 0.0
            self.p = self.p / self.p.sum() if self.p.sum() > 0 else \
                fallback(self.alive, {"body_room": None, "caller": 0})

    def posterior(self):
        return self.p.copy()


# ---------------------------------------------------------------------------
# particle filter
# ---------------------------------------------------------------------------

P_FLOOR = 1e-9


def fallback(living, info):
    """The evidence ruled out every living suspect, which only happens when the impostor
    breaks the model (for example one that reports its own kill). Start over evenly on the
    living suspects, leaving out the reporter unless nobody else is left."""
    p = np.zeros(N)
    p[1:] = np.asarray(living, dtype=float)[1:]
    if info["body_room"] is not None and 0 < info["caller"] and p.sum() > p[info["caller"]]:
        p[info["caller"]] = 0.0
    return p / p.sum()


def _systematic(w, u0):
    c = np.cumsum(w / w.sum())
    c[-1] = 1.0
    return np.searchsorted(c, (u0 + np.arange(len(w))) / len(w))


def _shift(r, rooms):
    """Map a draw r in 0..8 to a room other than `rooms`."""
    return np.where(r < rooms, r, r + 1)


class ParticleFilter:
    """One block of n particles per impostor hypothesis k = 1..6. Each particle is a full
    hidden world (positions, alive, targets, work, cooldown, bodies). Observations are exact
    in the game, so a mismatch is scored eps per disagreement instead of zero, which keeps
    blocks alive when the sampled worlds are slightly off. The identity posterior is updated
    with each block's mean weight, the estimate of P(o_t | k, history).

    Factored resampling (Ng, Peshkin and Pfeffer 2002): observations that tie players
    together (Admin counts, whether a meeting fired, the detective being alive) reweight whole
    particles. Observations about one player (seen or not in the detective's room, on camera,
    their body) resample only that player's columns. A plain joint filter had to get all six
    hidden players right in the same particle and drifted to about 0.2 total variation from
    the exact filter within 30 ticks even with 8,000 particles per block.

    Common random numbers: every block uses the same random draws for each player, so a
    crewmate's particles are identical across blocks until a kill makes the hypotheses differ.
    Without this, sampling noise in the block weights moved the identity posterior every tick
    even when the observation said nothing about the impostor."""

    def __init__(self, n=500, eps=1e-3, seed=0, temper=1.0, exact_claims=True, eps_pos=None):
        """temper: identity updates use likelihood ** temper (a tempered or power likelihood,
        a standard guard against an overconfident misspecified model).
        exact_claims: score meeting claims with exact per player forward vectors instead of
        particle room counts, which were the main source of Monte Carlo noise.
        eps_pos: mismatch penalty used when resampling (which worlds survive), kept hard so
        sampled worlds agree with the sightings; eps only scores the identity."""
        self.n, self.eps, self.temper, self.exact_claims = n, eps, temper, exact_claims
        self.eps_pos = eps if eps_pos is None else eps_pos
        self.rng = np.random.default_rng(seed)

    def reset(self, cfg, rng=None):
        if rng is not None:
            self.rng = rng
        self.cfg = cfg
        self.tps, self.kc, self.p_rand = cfg["ticks_per_step"], cfg["kill_cooldown"], cfg["p_random_step"]
        M = self.n * (N - 1)
        self.M = M
        self.imp = np.repeat(np.arange(1, N), self.n)
        self.p = np.r_[0.0, np.full(N - 1, 1.0 / (N - 1))]
        self.alive = np.ones((M, N), dtype=bool)
        self.round_start = 0
        self.T = bot_transition(self.tps, self.p_rand)
        self.living = np.ones(N, dtype=bool)          # known alive as of the last meeting
        self._round_start()

    def _round_start(self):
        M = self.M
        self.pos = np.full((M, N), CAFETERIA)
        self.work = np.zeros((M, N), dtype=int)
        self.body = np.full((M, N), -1)
        self.cool = np.full(M, self.kc)
        self.flee = np.zeros(M, dtype=bool)
        r = np.tile(self.rng.integers(N_ROOMS - 1, size=(self.n, N)), (N - 1, 1))
        self.target = _shift(r, self.pos)
        self.alpha = np.tile(start_distribution(), (N, 1))

    def _shared(self, draw):
        """One draw per particle index, repeated in every block (common random numbers)."""
        return np.tile(draw(self.n), N - 1)

    # ---- transition --------------------------------------------------------

    def _predict(self, det_room):
        M, rows = self.M, np.arange(self.M)
        rng = self.rng
        for i in range(1, N):
            rand = self._shared(rng.random) < self.p_rand
            u = self._shared(rng.random)
            un = self._shared(rng.random)
            r1 = self._shared(lambda n: rng.integers(N_ROOMS - 1, size=n))
            r2 = self._shared(lambda n: rng.integers(N_ROOMS - 1, size=n))
            a = self.alive[:, i]
            p, g, w = self.pos[:, i], self.target[:, i], self.work[:, i]
            flee = a & (self.imp == i) & self.flee
            at = (p == g)
            working = a & at & (w < self.tps) & ~flee
            fresh = a & at & (w >= self.tps) & ~flee
            g[fresh] = _shift(r1[fresh], p[fresh])
            moving = a & ~working & ~flee
            step = STEP_PAD[p, g, np.minimum((u * N_STEPS[p, g]).astype(int), STEP_PAD.shape[2] - 1)]
            nb = NB_PAD[p, (un * DEG[p]).astype(int)]
            newp = np.where(moving, np.where(rand, nb, step), p)
            newp[flee] = nb[flee]
            g[flee] = _shift(r2[flee], newp[flee])
            w[working] += 1
            w[moving | flee] = 0
            self.pos[:, i] = newp
        self.flee[:] = False
        self.pos[:, 0] = det_room

        # kill
        ip = self.pos[rows, self.imp]
        same = (self.pos == ip[:, None]) & self.alive
        same[rows, self.imp] = False
        can = (self.cool == 0) & (same.sum(1) == 1)
        victim = same.argmax(1)
        kr = rows[can]
        self.alive[kr, victim[can]] = False
        self.body[kr, victim[can]] = ip[can]
        self.cool = np.where(can, self.kc, np.maximum(self.cool - 1, 0))
        self.flee = can

        # would a living crewmate stand with a body (a report and a meeting)?
        crew = self.alive.copy()
        crew[rows, self.imp] = False
        report = np.zeros(M, dtype=bool)
        for j in range(N):
            b = self.body[:, j]
            report |= (b >= 0) & ((self.pos == b[:, None]) & crew).any(1)
        return report

    # ---- updates -----------------------------------------------------------

    def observe(self, obs):
        if obs["t"] == 0:
            return
        room = obs["room"]
        report = self._predict(room)
        if self.exact_claims:
            forward_step(self.alpha, self.T, obs, [j for j in range(1, N) if self.living[j]])

        # observations about one player at a time (first, so the joint checks below, such as
        # "I was alone with j and survived", see positions already matched to the sightings)
        miss = ((self.pos == room) & self.alive) != np.isin(np.arange(N), obs["others"])
        miss = miss.astype(float)
        miss += (self.body == room) != np.isin(np.arange(N), obs["bodies"])
        if "cams" in obs:
            for c, ids in obs["cams"].items():
                miss += ((self.pos == c) & self.alive) != np.isin(np.arange(N), ids)
        self._reweight_players(self.eps ** miss, self.eps_pos ** miss)

        # observations that tie players together: weight and resample whole particles
        joint = 3.0 * ~self.alive[:, 0]                     # the detective is alive in reality
        if not obs.get("meeting", False):
            joint += report                                 # no meeting happened
        if "admin" in obs:
            counts = np.zeros((self.M, N_ROOMS), dtype=int)
            for i in range(N):
                a = self.alive[:, i]
                np.add.at(counts, (np.arange(self.M)[a], self.pos[a, i]), 1)
            joint += np.abs(counts - np.array(obs["admin"])).sum(1) / 2
        if joint.any():
            self._reweight_joint(self.eps ** joint, self.eps_pos ** joint)

    def _update_identity(self, like):
        p = self.p.copy()
        p[1:] *= like ** self.temper
        if p.sum() > 0:
            p /= p.sum()
            # floor suspects not known to be dead, so a long run of small likelihoods cannot
            # underflow a player to exactly zero and lock the belief
            floor = self.living & (np.arange(N) > 0)
            p[floor] = np.maximum(p[floor], P_FLOOR)
            self.p = p / p.sum()

    def _take(self, rows, idx, cols=slice(None)):
        for a in ("pos", "work", "body", "alive", "target"):
            arr = getattr(self, a)
            arr[rows, cols] = arr[rows[idx], cols]

    def _reweight_joint(self, w, w_res):
        """w scores the identity, w_res (a harder mismatch penalty) picks the survivors."""
        self._update_identity(w.reshape(N - 1, self.n).mean(1))
        wb = w_res.reshape(N - 1, self.n)
        u0 = self.rng.random()
        for b in range(N - 1):
            rows = np.arange(b * self.n, (b + 1) * self.n)
            idx = _systematic(wb[b], u0)
            self._take(rows, idx)
            self.cool[rows] = self.cool[rows[idx]]
            self.flee[rows] = self.flee[rows[idx]]

    def _reweight_players(self, w, w_res):
        """w is (M, N): one weight per particle and player, used for the identity; w_res is
        the same with the harder resampling penalty. Players are resampled independently
        inside each block, the impostor's cooldown and flee go with it."""
        like = np.ones(N - 1)
        u0 = self.rng.random(N)
        for b in range(N - 1):
            k = b + 1
            rows = np.arange(b * self.n, (b + 1) * self.n)
            for j in range(1, N):
                wj = w[rows, j]
                if (wj == wj[0]).all():
                    like[b] *= wj[0]
                    continue
                like[b] *= wj.mean()
                idx = _systematic(w_res[rows, j], u0[j])
                self._take(rows, idx, j)
                if j == k:
                    self.cool[rows] = self.cool[rows[idx]]
                    self.flee[rows] = self.flee[rows[idx]]
        self._update_identity(like)

    def meeting(self, info, alpha=0.5):
        living = np.zeros(N, dtype=bool)
        living[info["living"]] = True
        # who is alive and where the reported body lies
        miss = (self.alive[:, 1:] != living[1:]).sum(1).astype(float)
        if info["body_room"] is not None:
            for v in info["reported"]:
                miss += self.body[:, v] != info["body_room"]
        w = self.eps ** miss
        wb = w.reshape(N - 1, self.n)
        like = wb.mean(1)
        # claims: exact per player forward vectors, or room counts in each block
        L = claim_matrix(info["claims"][0], info["t"] - self.round_start)
        if self.exact_claims:
            crew, imp = claim_likelihoods(self.alpha, info["claims"], L, floor=1e-4)
            for b in range(N - 1):
                if b + 1 in info["claims"]:
                    like[b] *= imp[b + 1] / crew[b + 1]   # the other claims are common to all blocks
        else:
            for b in range(N - 1):
                k = b + 1
                ww = wb[b]
                s = ww.sum()
                pos = self.pos[b * self.n:(b + 1) * self.n]
                for j, claim in info["claims"].items():
                    if j == 0:
                        continue
                    pj = pos[:, j]
                    hit = (L[pj, claim] * ww).sum() if j == k else ww[pj == claim].sum()
                    like[b] *= (hit + alpha / N_ROOMS) / (s + alpha)
        p = self.p.copy()
        p[1:] *= like ** self.temper
        p[~living] = 0.0
        cand = living.copy()
        cand[0] = False
        if info["body_room"] is not None and info["caller"] != 0:
            p[info["caller"]] = 0.0          # the base impostor never reports
            cand[info["caller"]] = False
        if p.sum() > 0:
            p /= p.sum()
            p[cand] = np.maximum(p[cand], P_FLOOR)      # no underflow to exactly zero
            self.p = p / p.sum()
        else:
            self.p = fallback(living, info)
        self.alive[:] = living
        self.living = living.copy()
        self.round_start = info["t"]
        self._round_start()

    def after_vote(self, j):
        if j is not None:
            self.alive[:, j] = False
            self.living[j] = False
            self.p[j] = 0.0
            self.p = self.p / self.p.sum() if self.p.sum() > 0 else \
                fallback(self.living, {"body_room": None, "caller": 0})

    def posterior(self):
        return self.p.copy()

    def sample_world(self, rng):
        """One full hidden world drawn from the belief, in the form Game.from_world takes
        (bar, t, button_used and the detective's own state are filled in by the caller)."""
        b = rng.choice(N - 1, p=self.p[1:] / self.p[1:].sum())
        i = b * self.n + int(rng.integers(self.n))
        alive = self.alive[i].tolist()
        alive[0] = True
        w = self.work[i]
        return {"impostor": b + 1, "pos": self.pos[i].tolist(), "alive": alive,
                "target": [None] + self.target[i, 1:].tolist(),
                "work": [int(x % self.tps) for x in w], "done": [bool(x >= self.tps) for x in w],
                "cooldown": int(self.cool[i]), "fleeing": bool(self.flee[i]),
                "bodies": [(int(self.body[i, j]), j) for j in range(N) if self.body[i, j] >= 0]}

    def room_marginals(self):
        """P(player j in room r), averaged over blocks with the identity posterior."""
        m = np.zeros((N, N_ROOMS))
        for b in range(N - 1):
            pos = self.pos[b * self.n:(b + 1) * self.n]
            al = self.alive[b * self.n:(b + 1) * self.n]
            for j in range(1, N):
                m[j] += self.p[b + 1] * np.bincount(pos[al[:, j], j], minlength=N_ROOMS) / self.n
        return m
