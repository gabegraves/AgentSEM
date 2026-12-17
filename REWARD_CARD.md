# How the Virtual SEM grades a search

## Objective and observations

One controller must locate defects or measure a dimension or angle across nine tasks. It starts with a misaligned column and an unknown position. It sees the task description, scan pixels, stage and beam settings, meter readings and alarms. The organizers’ simulator keeps the target hidden and grades the submitted answer independently.

The controller moves the stage, changes magnification, focus, stigmation, beam and detector settings, waits for scans and submits a position or scalar. Scored runs lock automatic focus and stigmation.

## Budgets and stopping

All nine official task descriptions specify 600 s of scored time, 150 actions and one submission per operator per task. The server counts wall time less its waits for the simulator. The server counts each `set`, `act` and `submit` call as one write. Waiting does not. These tasks have no dose budget.

The practice controller checks the remaining budget, image freshness, sharpness and alarms before answering. In one [official failure](PITFALLS.md#a-fallback-answered-after-the-quality-check-failed), a different solver submitted an angle despite a failed sharpness check. See [budget and validate](agentsem/episode.py) for the practice checks. The server ends a solved run on acceptance. A wrong answer exhausts the single attempt. Exhausting a budget or giving up also ends the run. An unsolved task scores zero.

## Accepted answers

The [participant guide, sections 2 and 7](https://virtual-sem-hackathon.bracara-photonics.com/guide) and [API reference](https://virtual-sem-hackathon.bracara-photonics.com/docs) give the rule. With these tasks’ 900 s reference time and no dose term, it is

```text
score = max(0, 1000 × q × exp(−t / 900) − 50 × touch_alarms − 100 × (attempt − 1))
```

Here t is scored seconds at submission. Each alarm for bringing the stage too close to the lens costs 50 points. The 100-point penalty per prior submission never applies on the sole attempt. Quality q is one minus half the error divided by tolerance. Error is stage distance for a location or relative error for a measurement. The server rounds to two decimals and counts the best operator score per task for the team.

The [nine counting scores](official/results.json) total 8,936.92 of 9,000. The [two other official attempts](official/other_attempts.json) did not raise the total. The [selected practice series](practice/timing.json) earned no points. Replay checks the earlier controller’s answers against the recorded practice answers and cannot issue new grades.

These settings and tolerances describe the simulator. A physical SEM needs separate pixel-scale, beam-response, drift and safety measurements before use.
