# Spec: `ducksim/soccer/twin_report.py`

Write ONE new file, `ducksim/soccer/twin_report.py`. Do not change any other file.

It summarises and compares duck-sim soccer runs made by `ducksim/soccer/run_episodes.py`. It must run with plain
`python3` (standard library only: json, glob, math, os, argparse, statistics). **No numpy.**

## Input

Each run directory (for example `/tmp/v2_ep10`) holds:

- `results.json`: a dict. `rows` is a list, one per episode:
  `{"episode": 0, "outcome": "scored" | "own_goal" | "time_out" | "not_upright" | "client_exit", "time_s": 69.84,
  "kicks": 1, "falls": 0, "outs": 0, "seen_frac": 0.693, "first_seen_s": 4.4, "duck": [...], "ball": [...]}`.
  Skip rows whose outcome is `not_upright`.
- `epNNN.jsonl`: the intent client's log, one JSON object per 10 Hz step, with at least
  `"t"` (seconds, float) and `"mode"` (int: 0 walk, 1 down, 2 kick, 3 look at the ball before a kick, 4 head neutral
  before a kick). Older logs may have no `"mode"`: treat a missing mode as 0.
- `epNNN.trace.jsonl`: the referee's truth, about 5 lines per second:
  `{"t": 1797419640.22, "duck": [x, y, z, yaw], "ball": [x, y], "tilt": 1.7}`.
- Ignore `*.err` files.

Sample data to develop and test against (do not copy it into the repo):
`C:\Users\DELL\AppData\Local\Temp\claude\D--Chatbot-Agents-in-action-endurance-kit-web-ui\fb4c6c88-d16a-49a1-b698-f4d03383af16\scratchpad\twin_logs\`
with `v2_smoke`, `v2_ep10`, `v3g_smoke`, `v3g_ep10`.

## Command line

```
python3 twin_report.py --run v2=/tmp/v2_smoke,/tmp/v2_ep10 --run v3g=/tmp/v3g_smoke,/tmp/v3g_ep10 [--json out.json]
```

`--run TAG=DIR[,DIR...]` may repeat (one or more tags). The batch name of a directory is its basename with the
`TAG_` prefix removed (`/tmp/v2_ep10` with tag `v2` → `ep10`); if the prefix is absent, use the whole basename.

## Output

Print to stdout. Every line starts with `[REPORT] `. Labels in Vietnamese, in the style of the other tools in
this folder (see `run_episodes.py`, `analyze_twin.py`): decimal comma is NOT required, use `.`; percentages with
one decimal.

1. **Per tag** (all its directories pooled): episodes N; goals n/N = rate ± standard error (sqrt(p(1-p)/N));
   own goals; time-outs; median time to goal over scoring episodes; goals within 30 s and within 60 s (counts);
   kicks, falls, outs per episode (means); mean seen_frac.
2. **Per tag and batch**: one line per batch: `ep10 7/10` style, so batches can be compared.
3. **Paired comparison** for every pair of tags (A, B) in the order given: match episodes on (batch name, episode
   index) present in both. Print: pairs, both scored, only A scored, only B scored, neither; then one line per
   discordant episode: batch, episode, A outcome and time, B outcome and time, B kicks and falls. Then an exact
   two-sided McNemar p-value: binomial test of the discordant counts with p = 0.5
   (p = min(1, 2 · sum_{k ≤ min(b, c)} C(b+c, k) / 2^(b+c))).
4. **Modes from the client logs**, per tag: share of logged steps in each mode (walk, down, kick, look, head
   neutral) over all episodes; per episode: look-phase starts (mode becomes 3), look → head neutral (3 then 4),
   look aborted (3 then 0), kicks started (mode becomes 2).
5. **Ball rolling resistance from the traces**, all tags pooled and per tag: take every three consecutive trace
   lines a, b, c with 0.15 < (b.t − a.t) < 0.3 and 0.15 < (c.t − b.t) < 0.3; skip if the ball is within 0.3 m of the
   duck (x, y) in any of the three, or outside |x| ≤ 1.35, |y| ≤ 0.85 in any of them. v1 = |b.ball − a.ball| / dt1,
   v2 = |c.ball − b.ball| / dt2, v = (v1 + v2) / 2; skip v < 0.03; deceleration = (v2 − v1) / ((dt1 + dt2) / 2).
   Bin by speed in 0.1 m/s steps (the last bin is ≥ 0.8). For each bin print the sample count, the median
   deceleration (m/s²) and the median of deceleration / v (1/s).
6. `--json PATH`: write every number above in one JSON object.

Handle missing or empty files without crashing (report what is missing on a `[REPORT]` line). Episodes are
`epNNN` with NNN = the `episode` index in `results.json`.

## Code style

Match `analyze_twin.py`: a module docstring in Vietnamese saying what the tool does and how to run it, short
functions, Vietnamese comments only where they explain something not obvious. No classes needed.

## Check before you finish

Run it on the sample data:

```
python twin_report.py --run v2=<sample>/v2_smoke,<sample>/v2_ep10 --run v3g=<sample>/v3g_smoke,<sample>/v3g_ep10
```

Expected from these batches: v2 smoke 5/5 and ep10 7/10; v3g smoke 3/5 and ep10 6/10. Paste the full output at
the end of `ducksim/soccer/TWIN_REPORT_PROGRESS.md` (create it) together with a short note of what you did. If you
are interrupted, the next run continues from that progress file.
