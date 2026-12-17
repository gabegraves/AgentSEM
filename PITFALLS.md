# What went wrong in practice and official runs

## A sharp pattern in one direction hid a weak one

On the selected broken-wire chip, the fine-wire power-to-noise ratio reached only 15.53. The first fit needs more than 25 in both directions. The controller used the coarse wires to adjust the beam and repeated the focus pair. At the same lower focus offset the ratio reached 2,252.05. Chamber pressure also changed, so the two images cannot isolate the effect of the stigmator.

Run `uv run --frozen python -m agentsem.replay track-crack`. [test_recompute_every_answer](tests/test_replay.py) checks the unusable first fit, the successful second fit and both pairs of readings. In the same file, `test_flat_wire_images_do_not_produce_a_focus_fit` removes the wire texture and checks that the estimate fails.

## A visible break failed the sharpness check

The [later practice test](comparison/outcomes.json) passed the wire short, then stopped on a different chip when the simulator rejected the [broken-wire view](comparison/rejected.png) for sharpness. The input stream changed from 16 to 8 bits along with the chip and code. Both wire tasks later passed with 8-bit images. The failure does not identify a cause.

[validate](agentsem/episode.py) checks local edge sharpness. [test_weak_final_needs_fine_tuning](tests/test_wire_focus.py) verifies that a blank final view is unsuitable. The local test is a control. It cannot reproduce the server’s rejection from the one comparison image.

## The controller could not isolate a pillar

In the last full practice series on `2aa77a3`, the coarse views stayed blurred. The locator could not isolate a pillar, so the controller withheld its answer. The [practice solver](agentsem/cone_angle.py) checks for an empty set of usable pillars in `_solve_cone_angle_inlens` and raises `NoTarget`. Run `uv run --frozen python -m agentsem.replay cone-angle` to see the earlier successful case. The failed trajectory is outside this archive.

A lens change sometimes produced very similar consecutive images. Blur alone can also do that, so an exposure at the old setting remains a hypothesis. In the [later angle source](scoring/b1871cf/agentsem/cone_angle.py), `_align_pillars_12k` revisits settings in reverse after a weak first sweep. [PairedInstrument._step](scoring/b1871cf/agentsem/paired.py) waits for the write before advancing an ordered exposure. The offline tests do not run this later code.

## A fallback answered after the quality check failed

In its [official pillar angle attempt](official/other_attempts.json), `agent-2` could not fit the outer edge width in the final image. That image failed the sharpness check for the multi-pillar method. The solver skipped the grid and submitted a fallback estimate from the rim and base of one pillar. The grader rejected it for relative error above 10%. The verdict does not identify the cause of the error.

The controller should withhold the answer if the image fails the sharpness check, even when the fallback returns a number. In the separate [multi-pillar solver used by `agent-1`](scoring/pillar/pillar_burst.py), `measure` flags a missing width and `aggregate` counts only valid pillars. The archive omits the failed solver and its official images.

## Check the recorded path

[RecordedScope._next](agentsem/replay.py) compares each request with the next saved observation. [test_changed_setting_rejects_replay](tests/test_replay.py) changes a setting and requests an image out of order. Both checks must fail on those altered inputs. Run the complete suite with `uv run --frozen python -m pytest -q`.
