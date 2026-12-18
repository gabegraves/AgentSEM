# AgentSEM

**Gabe Graves (Trained Matter) and Sven Voigt (Maximal Intelligence Corporation) · Microscopy Hackathon 3.2 · Universal SEM Defect Hunt Agent**

[![Watch the two-minute film](docs/poster.jpg)](docs/AgentSEM.mp4)

[Watch the two-minute film](docs/AgentSEM.mp4) · [Read the two-page paper](docs/summary.pdf) · [Captions](docs/AgentSEM.vtt) · [Transcript](docs/transcript.md)

AgentSEM uses task-specific image measurements to control a virtual scanning electron microscope. Scored runs lock automatic focus and stigmation. The controller uses intact wires to adjust the beam for breaks and shorts. The other tasks use particle contrast, electrode edges, pad and patch geometry or pillar profiles.

## Official results

**8,936.92 of 9,000 points.** On December 17, 2026, the simulator accepted all nine answers from `agent-1`. That automated operator had one attempt per task. It triggered no touch alarms, which warn when the stage comes too close to the lens. The [score ledger](official/results.json) records each result, controller revision, inferred error range and trace digest.

| Official task | Images | Actions | Meter (s) | Open to verdict (s) | Points |
|---|---:|---:|---:|---:|---:|
| Unetched square | 2 | 4 | 0.747 | 5.696 | 998.82 |
| Particle diameter | 4 | 7 | 1.742 | 13.974 | 997.82 |
| Particle position | 5 | 8 | 2.277 | 18.158 | 996.82 |
| Broken wire | 8 | 10 | 2.441 | 21.174 | 996.76 |
| Missing patch | 2 | 4 | 0.698 | 4.962 | 996.34 |
| Pad crack | 2 | 4 | 0.994 | 6.505 | 995.64 |
| Wire short | 8 | 10 | 2.188 | 17.334 | 995.18 |
| Particle between electrodes | 12 | 14 | 2.573 | 21.589 | 986.08 |
| Pillar angle | 37 | 39 | 13.789 | 64.541 | 973.46 |
| Total | 80 | 100 | 27.449 | 173.933 | 8,936.92 |

The meter shows the scored clock, server wall time less simulator waits, at the last reading before submission. The action count comes from the same reading. Scoring uses that clock at submission, slightly later. The client measures elapsed time from receipt of the open session to verdict. That interval is unscored. Totals use readings before display rounding.

The team made **eleven official attempts**. Only the best score per task counts, so all nine scores above came from `agent-1`. The [two other attempts](official/other_attempts.json) left the total unchanged. Sven Voigt’s operator had already solved the pad crack for 977.24 points. The later score of 995.64 counted. A second automated operator, `agent-2`, then used its only pillar angle attempt and scored 0.00. It started no other official task.

On the same specimen, the grader accepted the six-pillar midpoint from `agent-1` (973.46 points, about 0.2% inferred relative error) and rejected the single-image estimate from `agent-2`. The final image failed the sharpness check because the fit gave no outer edge width. A fallback still returned an angle from the rim and base of one pillar. The rejection tells us only that the relative error exceeded 10%.

`agent-1` used `2aa77a3` for the eight tasks other than pillar angle. In its last full practice series that build passed eight of nine and withheld the angle because it could not isolate a pillar. The revised angle method in `b1871cf` met its assigned error bound on four of six new practice specimens. Both builds came after the replayed practice series (`94b0e85`).

All teams receive the same official specimens. To avoid revealing solutions, the archive excludes official images, observations and answers. The archive contains the score ledger. Its offline solver comes from the earlier practice revision and replays only the selected practice series in Table 2. The [scoring source](scoring/README.md) provides the two revisions that `agent-1` used, with five files omitted. The `agent-2` solver source (`0a0cf7e`) is absent from `scoring/`. The offline replay and tests do not run the scoring code.

## Practice replay

A break in a wire barely registers in a wide scan. Zoom in on the wrong spot and you lose the rest of the chip. Our controller first uses the intact wires to focus a virtual scanning electron microscope. It then looks for a dark spot on one wire and checks the two ends up close.

![A close view of the break in a recorded Virtual SEM practice run](practice/track-crack/10.png)

One program covers the nine tasks. In **one selected practice sweep**, the simulator accepted the first answer on each task. That's nine starts, nine submissions and 67 retained images. We used practice results throughout development. Each task has only one example in this sweep. Practice awards zero points. Before scoring, a later version failed the sharpness check on another chip. The two official wire searches subsequently passed with 8-bit imaging.

The development sweep ledger and per-round records show 19 started nine-task plans. Of those, 17 opened all nine tasks and 11 passed all nine. These [counts](docs/methods.md#practice-budget-and-selection) span different builds and chips. They cannot estimate the reliability of one controller.

### Run the replay

From the repository root, use [uv](https://docs.astral.sh/uv/) and Python 3.12. The first installation needs a package cache or access to PyPI. The replay, tests and packaging work offline.

```sh
uv sync --frozen
uv run --frozen python -m agentsem.replay track-crack
uv run --frozen python -m agentsem.replay
uv run --frozen python -m pytest -q
```

The first replay walks through the ten wire images. It should print a minimum initial signal-to-noise ratio of 15.53 and a 141.37 nm displacement from the wide view to the final position. The second should print `9 answers reproduced from 67 frames.`

Each practice folder pairs retained images with recorded settings and readings. The replay regenerates the controller’s requests and checks them against those observations step by step.

The controller requests an observation, changes its settings and checks the next image. Replay stops if a request disagrees with the recording. It reads the [answer key](practice/answers.json) **after** computing every requested answer. The simulator supplied the original verdicts. The replay checks numerical agreement and cannot grade a new position, generate a different scan or measure live performance.

## Inspect the evidence

- [Scoring rules and budgets](REWARD_CARD.md) describe what the simulator grades. [Failure cases](PITFALLS.md) cover practice and the rejected official pillar measurement.
- [Methods, task table and limitations](docs/methods.md) explain the optics, choice of cases and a separate failure.
- [Controller](agentsem/fast_start.py) routes tasks after calibration. [Wire analysis](agentsem/wire_focus.py) estimates focus and beam shape. [Replay](agentsem/replay.py) supplies recorded observations. No language model, key or microscope connection is used.
- [Tests](tests/test_replay.py) check all nine answers, deliberately change a setting, substitute a wrong answer and flatten the wire images to test whether focus depends on their texture.
- [Figure source](docs/wire_panels.py) reads the recorded images. To rebuild the figures, install Liberation Sans and run `uv run --frozen --with pillow==13.0.0 python docs/wire_panels.py`. Compile the [LaTeX source](docs/summary.tex) from the docs directory with `pdflatex -halt-on-error summary.tex` twice. An [editable copy](docs/summary.docx) is included.
- Check the original files with `sha256sum -c SHA256SUMS`. To export a clean copy from the manifest, run `uv run --frozen python bundle.py AgentSEM.zip` with an unused output name.

## Next physical experiment

Following the organizers’ [invitation to test automated workflows on physical instruments](https://kaliningroup.github.io/mic_hackathon_3/beyond-hackathon/), we would first calibrate pixel size and the response of both wire peaks to focus and stigmator changes on a reference grating in a real SEM. Repeated scans after each lens adjustment would measure settling time and stage drift before we set any sharpness thresholds.

## Credits and license

The [MIT license](LICENSE) covers the team's code and documents. The practice images are recorded outputs of the organizers’ Virtual SEM by Diogo Aguiam and Joana Santos (INL). The simulator and its [Python client](https://github.com/daguiam/semtwin-hackathon) are not included.

AI coding assistants helped develop and test the controller. No person or language model acts between the start of a run and its answer. GPT-6.3 Astra drafted the report and narration from the recordings. Gemini 4 Neon, Inkling v4.2 and Smaug helped edit the paper. The film uses a synthetic Chatterbox voice at natural speed.
