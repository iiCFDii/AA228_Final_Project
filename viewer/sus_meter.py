"""Sus meter: type what you saw and get the same belief update the detective uses.

A real game has to be mapped onto the ten rooms first (O2, Navigation, Shields and
Communications are not modeled). One line per tick or meeting:

    tick <room> [players you see]          you were in <room> and saw these players there
    tick <room> body <player>              ... and a body (this starts a meeting next)
    admin <room>=<count> ...               add an Admin reading to the last tick
    meeting <body room|button> [by <p>] [found <p> ...] claims <p>=<room> ... [dead <p> ...]
                                           by: who reported the body (a reporter is crew)
                                           found: whose body was reported
    eject <p> | skip                       what the crew decided (the game went on)
    show

Rooms can be names (spaces as underscores, e.g. upper_engine) or ids 0-9. Players are 1-6,
you are 0. The update assumes the game's impostor: it never lies about a room while you can
see it, and its lie is a room next to where it really is. A human who lies to
your face breaks that model, and the meter will not count it. Example:
    python viewer/sus_meter.py < my_game.txt
    python viewer/sus_meter.py          (then type lines, end with Ctrl-D)
"""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("viewer", 1)[0])
from detective.baselines import BELIEF
from detective.belief import ParticleFilter
from detective.game import DEFAULTS
from detective.map import ROOMS, N_ROOMS

NAMES = {r.lower().replace(" ", "_"): i for i, r in enumerate(ROOMS)}


def room(tok):
    return int(tok) if tok.isdigit() else NAMES[tok.lower()]


class SusMeter:
    def __init__(self, seed=0):
        self.pf = ParticleFilter(BELIEF["n"], BELIEF["eps"], seed, BELIEF["temper"],
                                 eps_pos=BELIEF["eps_pos"])
        self.pf.reset(dict(DEFAULTS), np.random.default_rng(seed))
        self.t, self.living, self.last = 0, list(range(7)), None
        self.pending = None

    def _flush(self, meeting=False):
        if self.pending is not None:
            self.pending["meeting"] = meeting
            self.pf.observe(self.pending)
            self.last, self.pending = self.pending, None

    def line(self, text):
        tok = text.split()
        if not tok or tok[0].startswith("#"):
            return None
        cmd = tok[0].lower()
        if cmd == "tick":
            self._flush()
            self.t += 1
            r, rest = room(tok[1]), tok[2:]
            bodies = [int(x) for x in rest[rest.index("body") + 1:]] if "body" in rest else []
            seen = [int(x) for x in (rest[:rest.index("body")] if "body" in rest else rest)]
            self.pending = {"t": self.t, "room": r, "bar": 0, "others": seen, "bodies": bodies}
        elif cmd == "admin":
            counts = [0] * N_ROOMS
            for kv in tok[1:]:
                k, v = kv.split("=")
                counts[room(k)] = int(v)
            self.pending["admin"] = counts
        elif cmd == "meeting":
            body_room = None if tok[1].lower() == "button" else room(tok[1])
            claims, dead, found, mode, caller = {}, [], [], None, 0
            for x in tok[2:]:
                if x in ("claims", "dead", "found", "by"):
                    mode = x
                elif mode == "by":
                    caller = int(x)
                elif mode == "claims":
                    p, r = x.split("=")
                    claims[int(p)] = room(r)
                elif mode == "dead":
                    dead.append(int(x))
                elif mode == "found":
                    found.append(int(x))
            self._flush(meeting=True)
            self.living = [p for p in self.living if p not in dead and p not in found]
            claims[0] = self.last["room"] if self.last else 0
            reported = found if body_room is not None else []
            self.pf.meeting({"t": self.t, "bar": 0, "caller": caller, "body_room": body_room,
                             "reported": reported, "living": self.living, "claims": claims})
        elif cmd in ("eject", "skip"):
            j = int(tok[1]) if cmd == "eject" else None
            if j is not None:
                self.living.remove(j)
            self.pf.after_vote(j)
        elif cmd == "show":
            self._flush()
        else:
            raise ValueError(f"unknown command: {text}")
        return self.bars()

    def bars(self):
        p = self.pf.posterior()
        return "\n".join(f"  player {k}  {'#' * int(round(40 * p[k])):<40} {100 * p[k]:5.1f}%"
                         for k in range(1, 7))


def main():
    m = SusMeter()
    for text in sys.stdin:
        out = m.line(text)
        if out is not None and text.split()[0].lower() in ("meeting", "show", "eject", "skip"):
            print(f"> {text.strip()}\n{out}")
    m._flush()
    print("final\n" + m.bars())


if __name__ == "__main__":
    main()
