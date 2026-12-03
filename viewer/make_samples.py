"""Write a few sample replays (game log + HTML) for the demo, from evaluation seeds where the
detective faces at least two meetings.

usage: python viewer/make_samples.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from detective.game import play
from detective.planners import RolloutVoter
from viewer.make_replay import make_replay

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples")


def main(n=3, seed0=200_000):
    os.makedirs(OUT, exist_ok=True)
    s, made = seed0, 0
    while made < n:
        g = play(s, RolloutVoter(), log=True)
        if sum(0 in m["claims"] for m in g.meetings) >= 2:
            base = os.path.join(OUT, f"replay_seed{s}")
            g.write_log(base + ".jsonl")
            records = [json.loads(json.dumps(r)) for r in g.log]
            title = f"Seed {s}: rollout vote planner, {g.result} win ({g.reason})"
            with open(base + ".html", "w", encoding="utf-8") as f:
                f.write(make_replay(records, title))
            print("wrote", base + ".html", "|", title)
            made += 1
        s += 1


if __name__ == "__main__":
    main()
