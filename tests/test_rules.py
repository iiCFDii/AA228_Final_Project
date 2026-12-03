"""Rule by rule tests for the simulator.

Most tests stage a game: players are placed by hand, bots are told to stay and work where they
stand, and kills are off unless a test asks for them. A few tests replay logs of many games.
"""
import json

import numpy as np
import pytest

from detective.game import Game, play, N_PLAYERS, DETECTIVE
from detective.map import (NEIGHBORS, STEPS, CAFETERIA, WEAPONS, MEDBAY, UPPER_ENGINE, SECURITY,
                           ELECTRICAL, ADMIN, CAMERA_ROOMS)
from detective.policies import RandomWalker, TaskRunner

QUIET = dict(kill_cooldown=10_000, bar_steps=10_000)    # no kills, no task win
REACTOR = 4
SPREAD = [CAFETERIA] + [REACTOR] * 6                    # bots wait in Reactor, out of the way


class Script:
    """Plays the given actions, then works. Skips or votes as told. Records what it is shown."""
    name = "script"

    def __init__(self, actions=(), vote=None):
        self.actions = list(actions)
        self.vote_for = vote
        self.obs = []
        self.meetings = []

    def reset(self, rng, cfg):
        pass

    def observe(self, obs):
        self.obs.append(obs)

    def act(self):
        return self.actions.pop(0) if self.actions else ("work",)

    def vote(self, meeting):
        self.meetings.append(meeting)
        return self.vote_for


class Watcher:
    """Walks to a room, then looks (admin or cams) every tick."""
    name = "watcher"

    def __init__(self, room, look):
        self.goal, self.look = room, look

    def reset(self, rng, cfg):
        self.room = CAFETERIA

    def observe(self, obs):
        self.room = obs["room"]

    def act(self):
        if self.room == self.goal:
            return (self.look,)
        return ("move", STEPS[self.room][self.goal][0])

    def vote(self, meeting):
        self.room = CAFETERIA
        return None


class Counting(TaskRunner):
    name = "counting"

    def reset(self, rng, cfg):
        super().reset(rng, cfg)
        self.calls = 0

    def observe(self, obs):
        self.calls += 1
        super().observe(obs)

    def act(self):
        self.calls += 1
        return super().act()

    def vote(self, meeting):
        self.calls += 1
        return super().vote(meeting)


def staged(policy, where=None, impostor=1, dead=(), bodies=(), cooldown=None, config=None, seed=0):
    """A game with players placed by hand. Bots stay and work where they stand (for 3 ticks)."""
    g = Game(seed, policy, {**QUIET, **(config or {})})
    g.impostor = impostor
    for i, room in {**dict(enumerate(SPREAD)), **(where or {})}.items():
        g.pos[i] = room
        if i != DETECTIVE:
            g.target[i], g.done[i] = room, False
    for v in dead:
        g.alive[v] = False
    g.bodies = list(bodies)
    if cooldown is not None:
        g.cooldown = cooldown
    return g


def ticks(g):
    return [r for r in g.log if r["type"] == "tick"]


@pytest.fixture(scope="module")
def games():
    return [play(s, TaskRunner(), log=True) for s in range(300)] + \
           [play(s, RandomWalker(), log=True) for s in range(100)]


# ---- work (rule: bots work, impostor never fills the bar, exact step length) ---------------

@pytest.mark.parametrize("tps", [2, 3, 4])
def test_work_counters_follow_the_rules(tps):
    completed = worked = 0
    for s in range(15):
        g = Game(s, Script(), {**QUIET, "ticks_per_step": tps})
        for _ in range(60):
            before = [(g.pos[i], g.target[i], g.done[i], g.work[i]) for i in range(N_PLAYERS)]
            bar0 = g.bar
            g.step()
            gained = 0
            for i, (pos, target, done, w) in enumerate(before):
                works = i == DETECTIVE or (pos == target and not done)
                if works:
                    worked += i != DETECTIVE
                    assert g.pos[i] == pos
                    assert g.work[i] == (w + 1) % tps
                    if w + 1 == tps:
                        gained += i != g.impostor
                        completed += i != DETECTIVE
                else:
                    assert g.work[i] == 0 and g.pos[i] != pos
            assert g.bar == bar0 + gained
    assert worked > 100 and completed > 20


def test_step_takes_exactly_ticks_per_step_and_impostor_never_fills_bar():
    # 5 crew bots and the detective all work in place, the impostor fakes it
    g = staged(Script(), config={"bar_steps": 7})
    g.step()
    g.step()
    assert g.bar == 0
    g.step()
    assert g.bar == 6 and g.result is None


def test_non_work_actions_reset_the_work_counter():
    g = staged(Script([("work",), ("work",), ("move", WEAPONS), ("work",), ("work",), ("work",)]))
    seen = []
    for _ in range(6):
        g.step()
        seen.append(g.work[DETECTIVE])
    assert seen == [1, 2, 0, 1, 2, 0]
    assert g.done[DETECTIVE]

    g = staged(Script([("move", ADMIN)]))
    g.step()
    g.policy.actions = [("work",), ("work",), ("admin",), ("work",)]
    seen = []
    for _ in range(4):
        g.step()
        seen.append(g.work[DETECTIVE])
    assert seen == [1, 2, 0, 1]

    g = staged(Script(), where={0: SECURITY})
    g.policy.actions = [("work",), ("work",), ("cams",), ("work",)]
    seen = []
    for _ in range(4):
        g.step()
        seen.append(g.work[DETECTIVE])
    assert seen == [1, 2, 0, 1]


def test_meeting_resets_work_counters_and_redraws_targets():
    g = staged(Script([("work",), ("button",)]))
    g.step()
    assert sum(g.work[1:]) > 0
    g.step()
    assert len(g.meetings) == 1
    assert g.work == [0] * N_PLAYERS and g.done == [False] * N_PLAYERS

    for s in range(60):
        g = Game(s, Script([("button",)]), QUIET)
        before = list(g.target)
        g.step()
        assert len(g.meetings) == 1
        assert g.target[1:] != before[1:]
        assert all(g.target[i] != CAFETERIA for i in range(1, N_PLAYERS))


# ---- discovery ----------------------------------------------------------------------------

def test_lowest_living_crewmate_in_a_body_room_reports():
    p = Script()
    g = staged(p, where={3: WEAPONS, 5: WEAPONS, 2: WEAPONS}, impostor=6, dead=[2],
               bodies=[(WEAPONS, 2)])
    g.step()
    m = g.meetings[0]
    assert (m["caller"], m["button"], m["body_room"], m["reported"]) == (3, False, WEAPONS, [2])
    assert p.meetings[0]["caller"] == 3 and p.meetings[0]["reported"] == [2]


def test_detective_reports_when_standing_with_a_body():
    g = staged(Script(), where={0: WEAPONS, 3: WEAPONS, 2: WEAPONS}, dead=[2], bodies=[(WEAPONS, 2)])
    g.step()
    m = g.meetings[0]
    assert (m["caller"], m["button"], m["reported"]) == (0, False, [2])

    g = staged(Script(), where={0: WEAPONS, 2: WEAPONS}, dead=[2], bodies=[(WEAPONS, 2)])
    g.step()
    assert g.meetings[0]["caller"] == 0


def test_impostor_never_reports():
    g = staged(Script(), where={1: WEAPONS, 2: WEAPONS}, impostor=1, dead=[2], bodies=[(WEAPONS, 2)])
    g.step()
    assert g.meetings == [] and g.bodies == [(WEAPONS, 2)]
    # with a lower id than the crewmate beside the body, the crewmate still reports
    g = staged(Script(), where={1: WEAPONS, 4: WEAPONS, 2: WEAPONS}, impostor=1, dead=[2],
               bodies=[(WEAPONS, 2)])
    g.step()
    assert g.meetings[0]["caller"] == 4


def test_meeting_lists_only_bodies_in_the_callers_room():
    p = Script()
    g = staged(p, where={3: WEAPONS, 2: WEAPONS, 5: SECURITY, 6: SECURITY}, dead=[2, 6],
               bodies=[(WEAPONS, 2), (SECURITY, 6)])
    g.step()
    m = g.meetings[0]
    assert m["caller"] == 3 and m["body_room"] == WEAPONS and m["reported"] == [2]
    assert p.meetings[0]["reported"] == [2]


def test_reporter_in_logs_is_the_lowest_living_crewmate_in_a_body_room(games):
    reports = 0
    for g in games:
        imp, end = g.impostor, g.log[-1]
        meeting_ts = {m["t"] for m in g.meetings}
        for r in ticks(g):
            if r["t"] == end["ticks"] and r["t"] not in meeting_ts and end["reason"] in ("kills", "tasks"):
                continue                        # the game ended before the discover step
            rooms = {room for room, _ in r["bodies"]}
            want = [i for i in range(N_PLAYERS) if r["alive"][i] and i != imp and r["pos"][i] in rooms]
            got = [e["report"] for e in r["events"] if "report" in e]
            assert got == want[:1]
            reports += len(got)
    assert reports > 0


# ---- button -------------------------------------------------------------------------------

def test_button_calls_a_meeting_with_no_body():
    p = Script([("button",)])
    g = staged(p)
    g.step()
    m = g.meetings[0]
    assert (m["caller"], m["button"], m["body_room"], m["reported"]) == (0, True, None, [])
    assert p.meetings[0]["body_room"] is None and p.meetings[0]["reported"] == []
    assert g.button_used


def test_button_is_used_up_even_when_a_body_report_takes_the_meeting():
    g = staged(Script([("button",)]), where={0: CAFETERIA, 3: CAFETERIA, 2: CAFETERIA}, dead=[2],
               bodies=[(CAFETERIA, 2)])
    g.step()
    m = g.meetings[0]
    assert m["button"] is False and m["body_room"] == CAFETERIA and m["reported"] == [2]
    assert g.button_used


def test_button_pressed_as_the_detective_is_killed_calls_no_meeting():
    g = staged(Script([("button",)]), where={1: CAFETERIA}, impostor=1, cooldown=0)
    g.step()
    assert not g.alive[DETECTIVE] and g.meetings == []
    assert g.button_used and g.result is None
    g.step()                                    # the game goes on without the detective
    assert g.meetings == []


@pytest.mark.parametrize("actions", [
    [("move", 4)],                                  # not a neighbor
    [("move", CAFETERIA)],                          # staying put is not a move
    [("move", 6)],
    [("cams",)],                                    # not in Security
    [("admin",)],                                   # not in Admin
    [("move", UPPER_ENGINE), ("cams",)],
    [("move", ADMIN), ("move", CAFETERIA), ("admin",)],
    [("button",), ("button",)],                     # only once
    [("move", WEAPONS), ("button",)],               # only in Cafeteria
    [("move",)],
    [("move", 1, 2)],
    [("move", "x")],
    [("jump",)],
    [("work", "x")],
    ["work"],
    [("admin", 1)],
    [()],                                           # malformed actions raise ValueError
    [None],
    [("move", None)],
    [("move", 1.5)],
    [("move", True)],
    [["move", 1]],                                  # actions are tuples
])
def test_illegal_actions_raise(actions):
    g = staged(Script(actions))
    with pytest.raises(ValueError):
        for _ in actions:
            g.step()


def test_legal_actions_are_accepted():
    plan = [("move", np.int64(UPPER_ENGINE)), ("move", SECURITY), ("cams",), ("work",),
            ("move", UPPER_ENGINE), ("move", CAFETERIA), ("move", ADMIN), ("admin",),
            ("move", CAFETERIA), ("button",)]
    g = staged(Script(plan))
    g.log = []
    for _ in plan:
        g.step()
    assert len(g.meetings) == 1 and g.meetings[0]["button"]
    json.dumps(g.log)                           # numpy ints were cast, so the log serializes


# ---- kills --------------------------------------------------------------------------------

def test_kill_rule_scenarios():
    # off cooldown with exactly one other living player: that player dies
    g = staged(Script(), where={1: ELECTRICAL, 3: ELECTRICAL}, cooldown=0)
    g.step()
    assert not g.alive[3] and g.kills == [(1, 3, ELECTRICAL)] and g.bodies == [(ELECTRICAL, 3)]
    assert g.cooldown == g.cfg["kill_cooldown"]
    # on cooldown 1 nothing happens, the next tick it does
    g = staged(Script(), where={1: ELECTRICAL, 3: ELECTRICAL}, cooldown=1)
    g.step()
    assert g.alive[3] and g.cooldown == 0
    g.step()
    assert not g.alive[3]
    # two living others: no kill, and the cooldown stays at 0
    g = staged(Script(), where={1: ELECTRICAL, 3: ELECTRICAL, 4: ELECTRICAL}, cooldown=0)
    g.step()
    assert all(g.alive) and g.cooldown == 0
    # the detective counts as a victim and as a second player
    g = staged(Script(), where={0: ELECTRICAL, 1: ELECTRICAL}, cooldown=0)
    g.step()
    assert not g.alive[DETECTIVE]
    g = staged(Script(), where={0: ELECTRICAL, 1: ELECTRICAL, 3: ELECTRICAL}, cooldown=0)
    g.step()
    assert all(g.alive)
    # a dead player in the room does not count
    g = staged(Script(), where={1: ELECTRICAL, 3: ELECTRICAL, 4: ELECTRICAL}, dead=[4], cooldown=0)
    g.step()
    assert not g.alive[3] and g.kills[0][1] == 3
    # alone with only a body: nothing to kill
    g = staged(Script(), where={1: ELECTRICAL, 4: ELECTRICAL}, dead=[4], cooldown=0)
    g.step()
    assert g.kills == []
    # cooldown counts down by one per tick
    g = staged(Script(), cooldown=3)
    g.step()
    assert g.cooldown == 2


def test_no_kill_on_the_tick_the_bar_fills():
    g = staged(Script(), where={1: ELECTRICAL, 3: ELECTRICAL}, cooldown=2, config={"bar_steps": 6})
    for _ in range(3):
        g.step()
    assert g.result == "crew" and g.reason == "tasks" and g.t == 3
    assert g.kills == [] and g.alive[3]


def test_a_kill_that_leaves_one_crewmate_ends_the_game():
    g = staged(Script(), where={1: WEAPONS, 3: WEAPONS}, dead=[2, 4, 5, 6], cooldown=0)
    g.step()
    assert (g.result, g.reason) == ("impostor", "kills")


def test_impostor_flees_to_a_neighbor_after_a_kill():
    redrawn = 0
    for s in range(30):
        g = staged(Script(), where={1: ELECTRICAL, 3: ELECTRICAL}, cooldown=0, seed=s)
        g.step()
        assert g.pos[1] == ELECTRICAL
        g.step()
        assert g.pos[1] in NEIGHBORS[ELECTRICAL] and g.pos[1] != ELECTRICAL
        assert g.target[1] != g.pos[1]
        redrawn += g.target[1] != ELECTRICAL        # the old target was Electrical
    assert redrawn > 20


def test_a_meeting_on_the_kill_tick_cancels_the_flee():
    g = staged(Script(), where={1: ELECTRICAL, 3: ELECTRICAL, 5: WEAPONS, 2: WEAPONS}, dead=[2],
               bodies=[(WEAPONS, 2)], cooldown=0)
    g.step()
    assert len(g.meetings) == 1 and not g.alive[3]
    assert g.pos == [CAFETERIA] * N_PLAYERS and not g.fleeing


def test_kills_are_never_missed_in_logs(games):
    opportunities = 0
    for g in games:
        imp, cd, bar_steps = g.impostor, g.cfg["kill_cooldown"], g.cfg["bar_steps"]
        at_kill_step = cd
        for rec in g.log[1:]:
            if rec["type"] == "meeting":
                at_kill_step = cd
                continue
            if rec["type"] != "tick":
                continue
            kills = [e["kill"] for e in rec["events"] if "kill" in e]
            if rec["bar"] < bar_steps:
                before = list(rec["alive"])
                for v in kills:
                    before[v] = True
                here = [j for j in range(N_PLAYERS)
                        if j != imp and before[j] and rec["pos"][j] == rec["pos"][imp]]
                if at_kill_step == 0 and len(here) == 1:
                    assert kills == here
                    opportunities += 1
            at_kill_step = rec["cooldown"]
    assert opportunities > 20


def test_impostor_moves_to_a_neighbor_of_the_kill_room_on_the_next_tick(games):
    fled = 0
    for g in games:
        by_t = {r["t"]: r for r in ticks(g)}
        meeting_ts = {m["t"] for m in g.meetings}
        for r in ticks(g):
            for e in r["events"]:
                if "kill" in e and r["t"] not in meeting_ts and r["t"] + 1 in by_t:
                    assert by_t[r["t"] + 1]["pos"][g.impostor] in NEIGHBORS[e["room"]]
                    fled += 1
    assert fled > 20


# ---- bot movement -------------------------------------------------------------------------

def shortest_fraction(p_random, seeds=30, n=40):
    on_path = total = 0
    for s in range(seeds):
        g = Game(s, Script(), {**QUIET, "p_random_step": p_random})
        for _ in range(n):
            before = [(g.pos[i], g.target[i], g.done[i]) for i in range(N_PLAYERS)]
            g.step()
            for i in range(1, N_PLAYERS):
                pos, target, done = before[i]
                if pos == target and not done:
                    continue                    # worked, did not move
                total += 1
                on_path += g.pos[i] in STEPS[pos][g.target[i]]
    return on_path / total, total


def test_bots_walk_shortest_paths_when_nothing_is_random():
    frac, total = shortest_fraction(0.0)
    assert frac == 1.0 and total > 500


def test_bots_break_ties_between_shortest_paths_at_random():
    picks = {}
    for s in range(30):
        g = Game(s, Script(), {**QUIET, "p_random_step": 0.0})
        for _ in range(40):
            before = [(g.pos[i], g.target[i], g.done[i]) for i in range(N_PLAYERS)]
            g.step()
            for i in range(1, N_PLAYERS):
                pos, target, done = before[i]
                if not (pos == target and not done):
                    picks.setdefault((pos, g.target[i]), set()).add(g.pos[i])
    ties = [v for (a, b), v in picks.items() if len(STEPS[a][b]) > 1]
    assert len(ties) >= 3 and sum(len(v) > 1 for v in ties) >= 3


def test_random_steps_leave_the_shortest_path():
    frac, _ = shortest_fraction(1.0)
    assert 0.2 < frac < 0.8
    frac, _ = shortest_fraction(0.2)
    assert 0.8 < frac < 1.0


# ---- observations -------------------------------------------------------------------------

def test_observation_lists_living_others_and_bodies_in_own_room():
    p = Script()
    g = staged(p, where={0: WEAPONS, 3: WEAPONS, 4: WEAPONS, 2: WEAPONS}, dead=[2],
               bodies=[(WEAPONS, 2)])
    g.step()
    o = p.obs[-1]
    assert (o["room"], o["others"], o["bodies"], o["meeting"]) == (WEAPONS, [3, 4], [2], True)
    # bodies elsewhere are not listed
    p = Script()
    g = staged(p, dead=[2], bodies=[(MEDBAY, 2)], where={2: MEDBAY})
    g.step()
    assert p.obs[-1]["bodies"] == [] and p.obs[-1]["others"] == [] and not p.obs[-1]["meeting"]


def test_cameras_and_admin_show_only_living_players():
    p = Script([("cams",)])
    g = staged(p, where={0: SECURITY, 2: MEDBAY, 3: MEDBAY, 4: ELECTRICAL}, dead=[2])
    g.step()
    cams = p.obs[-1]["cams"]
    assert set(cams) == set(CAMERA_ROOMS)
    assert cams[MEDBAY] == [3] and cams[ELECTRICAL] == [4] and cams[CAFETERIA] == []

    p = Script([("admin",)])
    g = staged(p, where={0: ADMIN, 1: ADMIN, 2: ADMIN, 5: ELECTRICAL}, dead=[2])
    g.step()
    counts = p.obs[-1]["admin"]
    assert counts[ADMIN] == 2 and counts[ELECTRICAL] == 1 and sum(counts) == 6


def test_observations_in_logs_match_the_state(games):
    seen = bodies = 0
    for g in games:
        for r in ticks(g):
            o = r["det_obs"]
            if not r["alive"][DETECTIVE]:
                assert o is None
                continue
            room = r["pos"][DETECTIVE]
            assert o["room"] == room
            assert o["others"] == [j for j in range(1, N_PLAYERS) if r["alive"][j] and r["pos"][j] == room]
            assert o["bodies"] == [v for rm, v in r["bodies"] if rm == room]
            assert o["meeting"] == any("report" in e or "button" in e for e in r["events"])
            seen += 1
            bodies += len(o["bodies"])
    assert seen > 1000 and bodies > 5


@pytest.mark.parametrize("room,look", [(SECURITY, "cams"), (ADMIN, "admin")])
def test_cameras_and_admin_with_kills_on(room, look):
    checked = 0
    for s in range(60):
        g = play(s, Watcher(room, look), log=True)
        for r in ticks(g):
            o = r["det_obs"]
            if o is None:
                continue
            if "cams" in o:
                for rm in CAMERA_ROOMS:
                    assert o["cams"][rm] == [j for j in range(N_PLAYERS)
                                             if r["alive"][j] and r["pos"][j] == rm]
                checked += 1
            if "admin" in o:
                want = [0] * 10
                for j in range(N_PLAYERS):
                    if r["alive"][j]:
                        want[r["pos"][j]] += 1
                assert o["admin"] == want
                checked += 1
    assert checked > 100


def test_dead_detective_policy_is_never_called_again():
    dead_games = 0
    for s in range(300):
        p = Counting()
        g = Game(s, p)
        calls = None
        while g.result is None:
            g.step()
            if calls is None and not g.alive[DETECTIVE]:
                calls = p.calls
        if calls is not None:
            dead_games += 1
            assert p.calls == calls
    assert dead_games > 10


# ---- votes --------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [0, 5, 7, -1, "x", "1", True, 1.5])
def test_illegal_votes_raise(bad):
    g = staged(Script([("button",)], vote=bad), dead=[5])
    with pytest.raises(ValueError):
        g.step()


def test_legal_votes():
    g = staged(Script([("button",)], vote=np.int64(1)), impostor=1)
    g.log = []
    g.step()
    assert (g.result, g.reason) == ("crew", "ejected") and g.meetings[0]["ejected"] == 1
    json.dumps(g.log)
    g = staged(Script([("button",)], vote=None))
    g.step()
    assert g.meetings[0]["decision"] == "skip" and g.result is None


def test_ejecting_a_crewmate_that_leaves_one_ends_the_game():
    g = staged(Script([("button",)], vote=2), dead=[3, 4, 5, 6])
    g.step()
    assert (g.result, g.reason, g.t) == ("impostor", "kills", 1)
    g = staged(Script([("button",)], vote=2), dead=[4, 5, 6])      # two crewmates remain
    g.step()
    assert g.result is None and not g.alive[2]


# ---- randomness ---------------------------------------------------------------------------

def test_bot_positions_do_not_depend_on_the_detectives_policy():
    cfg = {**QUIET, "max_ticks": 60}
    for s in range(15):
        a = play(s, TaskRunner(), cfg, log=True)
        b = play(s, RandomWalker(), cfg, log=True)
        pa = [r["pos"][1:] for r in ticks(a)]
        pb = [r["pos"][1:] for r in ticks(b)]
        assert len(pa) == len(pb) == 60 and pa == pb


def test_crowd_vote_never_counts_the_impostor_as_a_witness():
    g = Game(0, Script())
    g.impostor = 1
    g.pos = [SECURITY] * N_PLAYERS
    g.pos[1] = ADMIN
    claims = {i: g.pos[i] for i in range(N_PLAYERS)}
    claims[2] = ADMIN                   # false, and only the impostor was in Admin to see it
    assert g._crowd_vote(claims) is None
    g.pos[3] = ADMIN                    # a truthful crewmate was there too
    claims[3] = ADMIN
    assert g._crowd_vote(claims) == 2
