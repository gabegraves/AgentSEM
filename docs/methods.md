# AgentSEM measurements and scoring

## Official results

**8,936.92 of 9,000 points.** On December 17, 2026, the simulator accepted all nine answers from `agent-1`. That automated operator had one attempt per task. It triggered no touch alarms, which warn when the stage comes too close to the lens. The [score ledger](../official/results.json) records each result, controller revision, inferred error range and trace digest.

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

The team made **eleven official attempts**. Only the best score per task counts, so all nine scores above came from `agent-1`. The [two other attempts](../official/other_attempts.json) left the total unchanged. Sven Voigt’s operator had already solved the pad crack for 977.24 points. The later score of 995.64 counted. A second automated operator, `agent-2`, then used its only pillar angle attempt and scored 0.00. It started no other official task.

On the same specimen, the grader accepted the six-pillar midpoint from `agent-1` (973.46 points, about 0.2% inferred relative error) and rejected the single-image estimate from `agent-2`. The final image failed the sharpness check because the fit gave no outer edge width. A fallback still returned an angle from the rim and base of one pillar. The rejection tells us only that the relative error exceeded 10%.

`agent-2` retained 22 images at 16 bits per pixel but used just one high-magnification image to estimate the angle. It took 24 actions before submission, with 14.784 s on the last meter reading and 89.099 s from opening to verdict. It submitted once, with no touch alarms. A private replay of that image reproduced the submission exactly. The earlier pad crack alarm count is inferred. Even a perfect answer with one alarm could earn at most 950 points.

`agent-1` used `2aa77a3` for the eight tasks other than pillar angle. In its last full practice series that build passed eight of nine and withheld the angle because it could not isolate a pillar. The revised angle method in `b1871cf` met its assigned error bound on four of six new practice specimens. Both builds came after the replayed practice series (`94b0e85`).

All teams receive the same official specimens. To avoid revealing solutions, the archive excludes official images, observations and answers. The archive contains the score ledger. Its offline solver comes from the earlier practice revision and replays only the selected practice series in Table 2. The [scoring source](../scoring/README.md) provides the two revisions that `agent-1` used, with five files omitted. The `agent-2` solver source (`0a0cf7e`) is absent from `scoring/`. The offline replay and tests do not run the scoring code.

### What cost points

The [organizers’ guide](https://virtual-sem-hackathon.bracara-photonics.com/guide?competition=sem-defect-hunt) gives the default formula for an accepted answer.

```text
score = 1000 · q · exp(−t / t_ref) · exp(−charge / dose_ref) − 50 · touch_alarms − 100 · (attempt − 1)
```

Here `q` is answer quality, `t` is server wall time less simulator waits and `t_ref` is 900 s. The variables `charge` and `dose_ref` denote delivered beam charge and reference dose. These tasks had no dose term. Each accepted run had zero touch alarms and one submission. The [API reference](https://virtual-sem-hackathon.bracara-photonics.com/docs) defines quality as one minus half the error divided by the tolerance. Error is distance for a position and relative error for a scalar measurement.

The grader rounds to two decimal places and does not return the exact target. We allowed 0.005 points either way and bounded the scoring time below by the last meter reading and above by adding the whole interval from the last wait request to the verdict. Inverting the formula at those limits and capping quality at one gives the ranges in the ledger. The bounds reflect timing and rounding uncertainty. The task descriptions specify the reference time, tolerances, clock and absence of a dose term. The organizers replay the runs to check scores.

To separate the two costs, we first evaluate an exact answer at the same time. It loses `1000 × (1 − exp(−t / 900))` points to time. The remaining loss comes from the quality factor at that time. Across the nine tasks the last meter readings give a lower bound of 30.36 of the 63.08 points lost to time. The two largest losses total 40.46 points.

- **Pillar angle lost 26.54 points.** The scored time lies between approximately 13.789 and 16.335 s. This assigns about 15.2–18.0 points to time and 8.5–11.3 to measurement error. After extra focus and stigmator adjustments, the meter read 10.282 s at the first usable pillar. By the sixth it read 13.789 s, more than the other eight tasks combined (13.660 s over 43 images and 109.392 s from opening to verdict). On a grid of up to nine pillars, we estimated taper from the radii at the top and base and also measured the width of the surrounding intensity halo from the same images. We dropped the highest and lowest values in each series, converted the mean halo width to an angle using a practice calibration, and averaged the two angle estimates. The inferred relative error was approximately 0.174–0.230% against a 10% tolerance.
- **The particle between electrodes lost 13.92 points.** The inferred position error was approximately 7.74–9.99 nm. Even a small displacement lowers quality within the 450 nm acceptance radius.

On the six practice specimens used to check the revised angle method, one of three estimates met the 0.30% error bound and all three in the other group met the 0.50% bound. Those four successes met the selection rule. Median projected relative standard error for nine pillars was 0.449% against a target of 0.35%, and median extra meter time was 3.077 s against 2.8 s. Two one-sided results left the 0.80% maximum-error target unverified. The experiment does not establish that the combined estimate beats either method alone.

## Selected practice series

We selected a complete nine-task practice sweep during development. All nine runs used the same controller build with two source probes, then a survey. The program uses task names to select measurements. It acts on image pixels and instrument readouts. Its coefficients and thresholds reflect earlier work on the virtual instrument. Transfer to a physical SEM would require new calibration and safety testing.

This practice table follows acquisition order. The paper orders both tables by official score. A frame is an image retained by the controller. The count excludes meter readings, waiting for scans and refreshes that produced no retained image. Each row has one start and one accepted first answer. Values are rounded for display. The [recorded answers](../practice/answers.json) use metres and radians.

The nine trials took 179.50 s in total. [Wall time](../practice/timing.json) includes opening the session, acquisition, calculation, communication and cleanup. The server meter and the simulated instrument clock stop here at the last retained image. These counters have different endpoints from the full client session. Practice wall time includes setup and cleanup, unlike both official time columns. The offline replay omits network delays and cannot predict a competition score.

| Task | Frames | Wall time (s) | First answer, in µm except for the angle |
|---|---:|---:|---:|
| Unetched square, side | 2 | 11.49 | 54.153 |
| Particle diameter | 7 | 22.08 | 5.302 |
| Particle position | 5 | 15.72 | (−314.603, −417.091) |
| Pillar angle from vertical | 10 | 20.97 | 0.152151 rad |
| Missing patch | 2 | 7.79 | (−1.571, −51.069) |
| Gold pad crack | 2 | 8.03 | (537.104, −150.001) |
| Particle between electrodes | 18 | 25.82 | (−98.571, 15.859) |
| Wire short | 11 | 41.62 | (−422.064, 233.230) |
| Broken wire | 10 | 25.97 | (−468.417, 71.200) |

## Ten views of one chip

Automatic focus and stigmation were locked for all nine official tasks. On both wire tasks the controller exploits the spectral peaks at the wire pitches. Astigmatism can blur one direction more than the other and weaken its peak. The other routines use particle contrast and boundaries for position and diameter, electrode edges and particle texture in the gap, pad or patch geometry for the crack and square tasks, and radial intensity profiles for pillar angle.

1. At 100× the controller located a boundary between regions with different wiring. It moved to the boundary to measure both directions in a single field.
2. At 2,000× it took a pair of images at focus offsets of ±45 µm and a second pair at two settings of a stigmator, which adjusts beam shape. For each direction it averaged along the wires and measured spectral power around the pitch frequency relative to the noise floor. The fine pattern's weakest ratio was 15.53. The first fit requires both directions to exceed 25 on every image. The program kept the coarse direction to adjust the beam, then repeated the focus pair. The second pair resolved both pitches, about 1.66 and 0.82 µm. The recovery check uses its own stricter limits. See [wire_focus.py](../agentsem/wire_focus.py).
3. A 650× image placed a candidate at column 516, row 267. At 6,400×, a backscatter image confirmed the discontinuity. The last scan used a different detector and a scan rotation of about 21°. The controller aligned this image to the wire axes. It matched a small patch around the two ends against its 180° rotation, then used half the displacement to refine the center. [The geometry code](../agentsem/asic.py) maps it back to the scan. Pixel-center calibration and the stage transform yield the final answer.
4. The two positions differ by 141.37 nm. This is a change in the prediction. The simulator graded only the final position. The earlier guess has no verdict. For a simple control on the same four probe images, replacing every image with its mean intensity makes the pitch estimate fail. That tests dependence on the pattern. It cannot establish a gain in task success.

## Paired measurements in Figure 1

The wire replay prints both pairs. Images 02 and 06 share the lower focus setting. Images 03 and 07 share the upper one. All four views use 2,000×, 15 kV, backscattered electrons and a 1 µs dwell. The stigmator controls changed from (0, 0) to (0.330, 0.535). Recorded pressure varied between 79.45 and 79.98 Pa, so this comparison cannot assign the gain to the stigmator alone.

| Focus offset | Initial fine-wire power / noise | After adjustment |
|---|---:|---:|
| −45 µm | 15.53 | 2,252.05 |
| +45 µm | 617.06 | 3,224.44 |

The ratio uses the three frequency bins around the peak in the spectrum of the mean row intensities. The denominator is three times the median power elsewhere in the search band. This measures how clearly the periodic pattern appears. It does not give an absolute focus error.

## A failure on another chip

Between the selected 16-bit series and the scoring revisions, a later build tested 8-bit streaming. The [separate record](../comparison/outcomes.json) contains both starts from a four-trial plan that stopped on the first failure. It passed the short task in 20.28 s. The second trial took 27.01 s. On the next chip the practice grader rejected the [final broken-wire view](../comparison/rejected.png) as “target not sharp.” Compare the [accepted and rejected practice images](wire_check.png). The chip, acquisition code and stream precision differed. We cannot assign the failure to a single change. The comparison supplies a failure image and verdicts only. None of its images enter the nine replays. Revision `2aa77a3` also used 8-bit images for both wire tasks and passed both in its full practice series and in official scoring.

## What is in this build

The numerical procedures in the root `agentsem/` package come from the frozen practice sweep. We extracted the task names, local checks and solving functions and removed the transport, session handling and submission code. The [offline reader](../agentsem/replay.py) follows only recorded paths. It checks the type and requested controls of each observation against the saved settings. It uses recorded instrument counters, ignores elapsed waits and cannot simulate charge recovery or alternative actions. It requires the last retained frame, reruns local quality checks and compares the recomputed answers within relative tolerance 10⁻⁸ or absolute tolerance 10⁻¹² in SI units.

The practice folders contain lossless 16-bit PNGs and a subset of the original panel readings and settings. Frame numbers are local ordinals. The comparison image preserves the original coarser intensity levels. The film and summary use contrast-adjusted crops, with marks added for explanation. The archive manifest covers the solver, inputs, expected outputs, tests and presentations. It verifies file integrity. The historical grades remain reported observations from the original simulator.

Gabe Graves and Sven Voigt are the AgentSEM team. AI assistants helped implement and review the image analysis during development. At run time the Python controller chooses its actions using numerical routines. No person or language model acts between the start of a run and its answer. The challenge and images use [Virtual SEM](https://github.com/daguiam/semtwin-hackathon) by Diogo Aguiam and Joana Santos (INL).

### Source notes

The practice table and wire sequence use the bundled [wire observations](../practice/track-crack/observations.json) and [other tasks](../practice/). The [organizers' starter guide](https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/1f534a229ef7a149782220b2094428c85e434ff6/3.%20Active%20Experiment/3.2_Universal%20SEM%20Defect%20Hunt%20Agent) describes the practice tasks, answer units and tolerances.

## Offline replay on December 17, 2026

The local replay read 67 recorded images and reproduced all nine answers. The solver uses image processing, calibrated thresholds and task identifiers. It requires no learned weights. This timing excludes acquisition, the instrument server and the network. The selected practice series originally took 179.50 s including those operations.

We ran `python -m agentsem.replay` on a shared Linux workstation with one 64-core AMD engineering-sample processor (family 25, model 1, 128 logical CPUs) and 503 GiB of usable RAM. The process had a six-CPU quota and a 24 GiB memory limit. CUDA was disabled. The measurements include a new Python process on each run and exclude installation. Other jobs were active.

Three runs took 10.68, 9.08, 9.42 s (median 9.42 s). Peak resident memory reported by GNU time was 204 MiB. These timings describe this replay on a shared machine. They are unsuitable for comparing controller speed across projects.

The replay used Python 3.12.12, NumPy 2.5.5, SciPy 1.18.1 and headless OpenCV 5.1.0.95. The [installed package list](../replay-versions.txt) records the environment used for this check.

## Practice budget and selection

At the last retained image of each task, the counters sum to 87 actions, 28.47 s on the server meter and 208.00 s on the simulated instrument clock. The meter counts server wall time less engine waits. The simulated clock advances during waits and acquisition. The [timing file](../practice/timing.json) records both. The offline observations retain only the server meter as `time_used`. The longest meter reading was 10.71 s on the wire short. The particle between electrodes used the most actions (20).

| Practice task | Actions | Server meter (s) | Simulated instrument (s) |
|---|---:|---:|---:|
| [track-short](../practice/track-short/observations.json) | 13 | 10.710 | 48.40 |
| [cone-angle](../practice/cone-angle/observations.json) | 12 | 4.608 | 15.50 |
| [track-crack](../practice/track-crack/observations.json) | 12 | 2.679 | 27.90 |
| [pad-crack](../practice/pad-crack/observations.json) | 4 | 0.604 | 7.75 |
| [particle-find](../practice/particle-find/observations.json) | 8 | 1.609 | 27.30 |
| [gap-particle](../practice/gap-particle/observations.json) | 20 | 3.478 | 25.35 |
| [particle-size](../practice/particle-size/observations.json) | 10 | 2.338 | 38.40 |
| [patch-etched](../practice/patch-etched/observations.json) | 4 | 0.672 | 6.30 |
| [patch-unetched](../practice/patch-unetched/observations.json) | 4 | 1.771 | 11.10 |

The retained development ledger (`sweeps.csv`, rounds 1–42) lists 20 plans that scheduled each practice task once. We checked all 166 opened sessions against the individual round records. One plan never started. Of the 19 that started, two stopped after six and seven starts respectively. Of the 17 that opened all nine tasks, 13 submitted nine answers and 11 passed all nine on their first submissions. We count a withheld answer or interrupted session as a missed task.

These counts cover only this development log. They exclude shorter planned experiments, separate precision tests and the second automated operator. Revisions, specimens and stopping decisions changed. The 11 successes in 19 started plans cannot establish the reliability of the scoring controller. The archive includes the selected series and the separate comparison outcomes. It does not contain the full development log.

The offline solver omits the instrument connection and submission transport. It cannot be used for official scoring. The service revision and original client hardware are not recorded in this package.
