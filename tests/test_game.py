import json
import pytest

from detective.game import Game, play, lie_options, N_PLAYERS, DETECTIVE
from detective.map import NEIGHBORS, CAFETERIA, SECURITY, ADMIN, CAMERA_ROOMS
from detective.policies import RandomWalker, TaskRunner


def logs(n=300, policy=TaskRunner, config=None):
    return [play(s, policy(), config, log=True) for s in range(n)]


@pytest.fixture(scope="module")
def games():
    return logs() + logs(200, RandomWalker)


def ticks(g):
    return [r for r in g.log if r["type"] == "tick"]


def test_same_seed_same_log():
    a = play(7, TaskRunner(), log=True).log
    b = play(7, TaskRunner(), log=True).log
    assert json.dumps(a) == json.dumps(b)
    c = play(8, TaskRunner(), log=True).log
    assert json.dumps(a) != json.dumps(c)


def test_impostor_is_a_bot_and_roughly_uniform(games):
    imps = [g.impostor for g in games]
    assert DETECTIVE not in imps
    for k in range(1, N_PLAYERS):
        assert imps.count(k) > len(games) / 6 * 0.6


def test_every_game_ends(games):
    for g in games:
        assert g.result in ("crew", "impostor", "timeout")
        assert g.log[-1]["type"] == "end"


def test_moves_follow_edges(games):
    for g in games:
        prev = [CAFETERIA] * N_PLAYERS
        for r in g.log[1:]:
            if r["type"] == "tick":
                for i in range(N_PLAYERS):
                    if r["alive"][i]:
                        assert r["pos"][i] == prev[i] or r["pos"][i] in NEIGHBORS[prev[i]]
                prev = r["pos"]
            elif r["type"] == "meeting":
                prev = [CAFETERIA] * N_PLAYERS


def test_kills_only_when_alone_and_off_cooldown(games):
    k = g_with_kill = 0
    for g in games:
        imp, cd = g.impostor, g.cfg["kill_cooldown"]
        last_cd = cd
        for r in g.log[1:]:
            if r["type"] == "meeting":
                last_cd = cd
                continue
            if r["type"] != "tick" or r["bar"] >= g.cfg["bar_steps"]:
                continue                    # a task win ends the tick before the kill step
            kills = [e for e in r["events"] if "kill" in e]
            if kills:
                k += 1
                v = kills[0]["kill"]
                assert last_cd == 0
                assert r["pos"][v] == r["pos"][imp]
                others = [j for j in range(N_PLAYERS) if j != imp and j != v
                          and r["alive"][j] and r["pos"][j] == r["pos"][imp]]
                assert others == []
                assert r["cooldown"] == cd
            else:
                assert r["cooldown"] == max(0, last_cd - 1)
            last_cd = r["cooldown"]
        g_with_kill += bool(g.kills)
    assert k > 0 and g_with_kill > 0


def test_bar_monotone_and_task_win(games):
    for g in games:
        bars = [r["bar"] for r in ticks(g)]
        assert bars == sorted(bars)
        if g.reason == "tasks":
            assert bars[-1] >= g.cfg["bar_steps"]
        else:
            assert bars[-1] < g.cfg["bar_steps"]


def test_claims(games):
    """Crewmates tell the truth. The impostor names a plausible lie or the truth when
    it has none or the detective can see it."""
    n = lies = 0
    for g in games:
        tk = {r["t"]: r for r in ticks(g)}
        start = 0
        for m in g.meetings:
            r = tk[m["t"]]
            pos = r["pos"]
            det = pos[DETECTIVE] if r["alive"][DETECTIVE] else None
            for i, room in m["claims"].items():
                if i == g.impostor:
                    opts = lie_options(pos[i], det, m["t"] - start)
                    assert room in opts if opts else room == pos[i]
                    assert room != det or pos[i] == det
                    lies += room != pos[i]
                else:
                    assert room == pos[i]
            start = m["t"]
            n += 1
    assert n > 0 and lies > 0


def test_meeting_resets_everyone_to_cafeteria():
    for s in range(100):
        g = Game(s, TaskRunner())
        while g.result is None:
            before = len(g.meetings)
            g.step()
            if len(g.meetings) > before:
                assert all(p == CAFETERIA for p in g.pos)
                assert g.cooldown == g.cfg["kill_cooldown"] and g.bodies == []


def test_win_conditions(games):
    for g in games:
        crew = sum(g.alive[i] for i in range(N_PLAYERS) if i != g.impostor)
        if g.reason == "ejected":
            assert g.meetings[-1]["ejected"] == g.impostor and g.result == "crew"
        elif g.reason == "kills":
            assert crew <= 1 and g.result == "impostor"
        elif g.reason == "tasks":
            assert crew >= 2
        elif g.reason == "timeout":
            assert g.t == g.cfg["max_ticks"]


def test_timeout():
    g = play(3, TaskRunner(), {"bar_steps": 10_000, "kill_cooldown": 10_000, "max_ticks": 50})
    assert g.result == "timeout" and g.t == 50


class Voter(TaskRunner):
    """Ejects a fixed player at the first meeting."""
    name = "voter"

    def __init__(self, j):
        self.j = j

    def vote(self, meeting):
        super().vote(meeting)
        return self.j if self.j in meeting["living"] else None


def test_ejecting_the_impostor_wins():
    for s in range(200):
        g0 = Game(s, TaskRunner())
        g = play(s, Voter(g0.impostor))
        if g.meetings and DETECTIVE in g.meetings[0]["claims"]:
            assert g.result == "crew" and g.reason == "ejected"
            return
    pytest.fail("no meeting in 200 games")


def test_crowd_rule_only_ejects_contradicted_claimants():
    g = Game(0, TaskRunner())
    imp = g.impostor
    crew = [i for i in range(1, N_PLAYERS) if i != imp]
    g.pos = [SECURITY] * N_PLAYERS
    g.pos[crew[0]] = ADMIN
    claims = {i: g.pos[i] for i in range(1, N_PLAYERS)}
    claims[imp] = ADMIN                     # crew[0] really was in Admin, the impostor was not
    assert g._crowd_vote(claims) == imp
    claims[imp] = CAFETERIA                 # nobody was in Cafeteria to contradict it
    assert g._crowd_vote(claims) is None


class Looker(TaskRunner):
    """Walks to Admin, reads it, walks to Security, watches cameras."""
    name = "looker"

    def reset(self, rng, cfg):
        super().reset(rng, cfg)
        self.seen = []

    def observe(self, obs):
        super().observe(obs)
        self.seen.append(obs)

    def act(self):
        if self.room == ADMIN and not any("admin" in o for o in self.seen):
            return ("admin",)
        if self.room == SECURITY and not any("cams" in o for o in self.seen):
            return ("cams",)
        self.target = ADMIN if not any("admin" in o for o in self.seen) else SECURITY
        self.worked = 3
        return super().act()


def test_admin_and_cameras_match_state():
    checked = 0
    for s in range(50):
        g = play(s, Looker(), {"kill_cooldown": 10_000}, log=True)
        for r in ticks(g):
            o = r["det_obs"]
            if o and "admin" in o:
                counts = [0] * 10
                for i in range(N_PLAYERS):
                    if r["alive"][i]:
                        counts[r["pos"][i]] += 1
                assert o["admin"] == counts
                checked += 1
            if o and "cams" in o:
                for room in CAMERA_ROOMS:
                    want = [i for i in range(N_PLAYERS) if r["alive"][i] and r["pos"][i] == room]
                    assert o["cams"][room] == want
                checked += 1
    assert checked > 0


def test_illegal_action_raises():
    class Bad(RandomWalker):
        def act(self):
            return ("admin",)
    with pytest.raises(ValueError):
        play(0, Bad())


def test_dead_detective_game_finishes():
    n = 0
    for g in logs(300):
        if not g.alive[DETECTIVE] and g.result is not None:
            n += 1
    assert n > 0


def test_dead_detective_bots_skip_by_default(games):
    n = 0
    for g in games:
        for m in g.meetings:
            if DETECTIVE not in m["claims"]:
                assert m["ejected"] is None
                n += 1
    assert n > 0


def test_crowd_option_can_eject():
    ejected = sum(any(m["ejected"] is not None for m in play(s, TaskRunner(), {"dead_vote": "crowd"}).meetings)
                  for s in range(300))
    assert ejected > 0
