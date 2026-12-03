import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "viewer"))
from make_replay import make_replay
from detective.baselines import ThresholdVoter
from detective.game import play
from detective.map import ROOMS


def test_replay_html():
    g = play(200000, ThresholdVoter(0.9, n=100), log=True)
    records = json.loads(json.dumps(g.log))   # mimic a file: int claim keys become strings
    page = make_replay(records, "test <game>")
    assert isinstance(page, str) and "<html" in page
    assert "http://" not in page and "https://" not in page
    assert '"seed": 200000' in page
    assert "test &lt;game&gt;" in page
    for name in ROOMS:
        assert name in page


def test_script_has_no_line_breaks_inside_strings():
    """A plain Python template turned "\\n" in the JavaScript into real line breaks inside JS
    string literals, which stopped the whole page from running."""
    page = make_replay([{"type": "header", "seed": 0, "config": {"bar_steps": 33}, "impostor": 1,
                         "policy": "x"}], "t")
    js = page.split("<script>\n", 1)[1]
    assert 'join("\\n")' in js and '"\\nGAME OVER' in js     # escapes reach the browser
    assert '("\n")' not in js and '"\nGAME OVER' not in js    # not real line breaks
