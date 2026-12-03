# A Detective Crewmate for a Simplified Among Us

In this rendition of Among Us I built a crewmate that plays as a detective in a scaled down version of the game, modeled as a POMDP. It never sees who the impostor is, so it keeps a calibrated probability for each player and uses it to decide where to walk, when to check the Admin map or the cameras, and whether to eject someone or skip at each meeting.

**Stanford AA228/CS238: Decision Making under Uncertainty, Fall 2026 Final Project**

![Replay of one test game](viewer/samples/demo_seed200008.gif)

## Project Overview

The game is a scripted simulator of 10 rooms from The Skeld with 7 players: the detective, 5 crewmate bots, and 1 impostor bot that kills when it is alone with someone and lies about its room at meetings. The detective's belief is a particle filter with one block of particles per suspect, with meeting claims scored exactly and a tempered identity update. On top of it sit a rollout vote planner, POMCP for movement and information gathering, and QMDP as a comparison. Key findings on 2,000 held-out test games:

- Voting from the belief is worth about 19 points: crew win rate goes from 57.3% (detective only does tasks) to 76.7% (rollout vote planner)
- The belief is calibrated: expected calibration error 0.012, Brier score 0.425
- The vote planner does not clearly beat a simple threshold rule (75.3%, paired difference +1.35 points, 95% CI [−0.5, 3.3])
- POMCP for movement ties walking to tasks (−0.3 points [−2.9, 2.2]); QMDP is worse (−5.9 [−8.6, −3.3]); Admin and cameras add nothing measurable
- The belief still ultimately helps against an impostor on a 2 tick kill cooldown instead of 5 (+37 to +45 points), but an impostor that reports its own kills breaks the "a reporter is crew" rule and the belief detectives actually end up doing worse than never voting

## Repository Structure

```
├── README.md
├── requirements.txt / environment.yml     # Python dependencies
├── detective/                  # The package
│   ├── map.py                  # Ten-room map, shortest paths, camera rooms
│   ├── game.py                 # Seeded game simulator, impostor styles, JSON-lines game logs
│   ├── policies.py             # Random walker and task runner
│   ├── belief.py               # Exact per-player filter and the particle filter
│   ├── baselines.py            # Contradiction counter, threshold voter, belief settings
│   ├── planners.py             # Rollout vote planner, QMDP, POMCP
│   └── stats.py                # Wilson confidence intervals
├── experiments/
│   ├── evaluate.py             # Run detectives on a seed block in parallel (main experiments)
│   ├── run_all.sh              # The main comparison, robustness, and budget runs
│   ├── sanity.py               # Simple detectives, win split and games per second
│   ├── tune_bar_cooldown.py    # Task bar / kill cooldown sweep
│   ├── baselines.py            # Threshold tuning and baseline evaluation
│   ├── vote_planner.py         # Rollout vote planner vs. baselines
│   ├── paired.py               # Paired bootstrap differences between detectives
│   ├── calibration.py          # Brier score, ECE, reliability bins
│   ├── filter_noise.py         # How much two seeded copies of the filter disagree, and why
│   ├── joint_vs_factored.py    # Plain joint particle filter vs. the factored one, against the exact filter
│   ├── meetings_out.py         # Meetings until the impostor is ejected
│   ├── figures.py              # Regenerates every paper figure from runs/
│   └── common.py               # Run folders and configs
├── runs/                       # Saved results: config.json, results.csv, log.txt per run
├── figures/                    # Paper figures (PDF and PNG)
├── viewer/
│   ├── make_replay.py          # Game log -> self-contained HTML replay
│   ├── make_samples.py         # Sample replays from test games
│   ├── sus_meter.py            # Command line sus meter (same belief update)
│   ├── record_demo.py          # Records a replay page to a GIF with a headless browser
│   └── samples/                # Three sample replays and the demo GIF
└── tests/                      # pytest suite (106 tests)
```

## Setup

### Requirements

- Python 3.12
- numpy, scipy, pandas, matplotlib, pytest (pinned in `requirements.txt`)
- No GPU needed

### Installation

```bash
conda env create -f environment.yml
conda activate cs238_project
# or: pip install -r requirements.txt
```

Run everything from the repository root.

## Tests

```bash
python -m pytest -q tests
```

The tests cover every game rule, the particle filter against the exact filter (kills off, no Admin), the planners, the impostor styles, the sus meter, and the replay page.

## Running the Experiments

Seeds 0 to 99,999 were used for development (including the task bar and cooldown sweep), 100,000 to 199,999 for tuning detective settings, and 200,000 and up for every reported number, so nothing reported was tuned on. Every detective plays the same seeds, and comparisons are paired.

```bash
# Main comparison, value of information, robustness, and POMCP budget (about 75 minutes on 14 workers)
bash experiments/run_all.sh python

# Baselines and the rollout vote planner
python -u experiments/baselines.py --games 2000 --tune_games 500
python -u experiments/vote_planner.py --games 2000 --theta 0.6 --rollouts 100

# One detective set on a custom seed block, written outside runs/
python -u experiments/evaluate.py --name my_run --games 200 --workers 8 \
    --policies "task_runner+threshold:theta=0.6+rollout_vote" --out /tmp/my_run
```

Each run writes `runs/<date>_<name>/` with `config.json` (all settings and seeds), `results.csv` (one row per game), and `log.txt`.

### Saved Runs

| Run | What it is |
|-----|-----------|
| `main_comparison` | All detectives, 2,000 test games: task runner, threshold, rollout vote planner, QMDP, POMCP with and without Admin/cameras |
| `baselines_and_vote_planner` | Baselines and the vote planner, 2,000 test games; source of the calibration figure |
| `style_short_cooldown`, `style_framer`, `style_self_report` | Impostors the detective does not model, 1,000 test games each |
| `pomcp_budget` | POMCP at 30 / 100 / 300 / 1,000 simulations per tick |
| `tune_*` | Held-out tuning: task bar and cooldown, belief tempering, threshold, POMCP settings |
| `first_filter` | The first, uncalibrated filter (overconfident: 98% predicted, 73% observed) |
| `sanity_1000` | Simple detectives and simulator speed |
| `filter_noise` | Disagreement between two seeded filters: particle-count claim scoring 0.27 TV, exact claim scoring 0.13 |
| `joint_vs_factored` | Room marginals vs. the exact filter with kills off, tick 30: joint filter 0.36 (2,000 particles) and 0.27 (8,000), factored 0.03 and 0.02 |

## Analysis and Figures

```bash
python experiments/figures.py                                         # all four result figures from runs/
python experiments/paired.py runs/2026-10-22_main_comparison          # paired differences with 95% CIs
python experiments/calibration.py runs/2026-10-22_baselines_and_vote_planner
python experiments/meetings_out.py runs/2026-10-22_main_comparison    # meetings until the impostor is out
python -u experiments/filter_noise.py --games 300 --workers 14       # filter noise between seeds (writes a new run)
python -u experiments/joint_vs_factored.py --seeds 12                # joint vs. factored filter (writes a new run)
```

| Detective (2,000 test games) | Crew win | vs. rollout vote planner |
|------|------|------|
| Task runner | 57.3% | −19.4 [−22.1, −16.7] |
| QMDP | 70.8% | −5.9 [−8.6, −3.3] |
| Threshold 0.6 | 75.3% | −1.35 [−3.3, 0.5] |
| Rollout vote planner | 76.7% | |
| POMCP | 76.4% | −0.3 [−2.9, 2.2] |
| POMCP, no Admin/cameras | 77.0% | 0.4 [−2.1, 2.9] |

## Demo

The replay viewer turns any game log into a single HTML page with the map, every player, each player's suspicion bar tick by tick, and every meeting with its claims and vote. The impostor stays hidden until you tick the box. Open any `viewer/samples/replay_seed*.html` in a browser.

```bash
python viewer/make_samples.py                          # three sample replays from test games
python viewer/make_replay.py game.jsonl replay.html    # any saved game log
python viewer/record_demo.py viewer/samples/replay_seed200008.html out.gif still.png <chromium binary>
```

The suspicion bars on a meeting frame show the belief going into the meeting, before the claims are counted.

The **sus meter** applies the same belief update to a game you type in: one line per tick with your room and who you saw, then the meeting claims. The input format is at the top of `viewer/sus_meter.py`. A real game has to be mapped onto the ten rooms first.

```bash
python viewer/sus_meter.py < my_game.txt
```

## Hardware

All runs used an AMD Ryzen 7 5800X3D (8 cores, 16 threads) under WSL2, with 14 worker processes. The simulator plays about 2,200 games per second with a simple detective. The main comparison takes about 30 minutes with POMCP at 1,000 simulations per tick costs about 0.6 seconds per tick.

## Citation

```
@misc{ciobanu2026detective,
  author = {Ciobanu, Christopher},
  title = {A Detective Crewmate for a Simplified Among Us},
  year = {2026},
  institution = {Stanford University, AA228/CS238}
}
```

## Acknowledgments

- M. J. Kochenderfer, T. A. Wheeler, and K. H. Wray, *Algorithms for Decision Making* (QMDP)
- D. Silver and J. Veness, Monte-Carlo Planning in Large POMDPs (POMCP)
- B. Ng, L. Peshkin, and A. Pfeffer, Factored Particles for Scalable Monitoring
- P. G. Bissiri, C. Holmes, and S. G. Walker, A General Framework for Updating Belief Distributions (tempered likelihood)
- Stanford AA228/CS238 course staff
