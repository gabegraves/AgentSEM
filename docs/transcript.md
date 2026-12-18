# Finding a broken wire in a simulated SEM image

Gabe Graves (Trained Matter) and Sven Voigt (Maximal Intelligence Corporation) · AgentSEM · Challenge 3.2

[Film](AgentSEM.mp4) · [English captions](AgentSEM.vtt) · [Methods and results](methods.md)

## What the film shows

The opening previews [scan 8](../practice/track-crack/08.png). The search begins with [the survey](../practice/track-crack/01.png). Compare [scan 2](../practice/track-crack/02.png) and [scan 6](../practice/track-crack/06.png) at the same focus offset. The change in the fine-wire signal measures the visibility of a periodic pattern. Only the position from the [final scan](../practice/track-crack/10.png) was graded.

The [selected practice sweep](../practice/timing.json) took 179.50 seconds across nine starts. A [later build](../comparison/outcomes.json) failed on a different chip. The [rejected view](../comparison/rejected.png) belongs to that second practice test.

The closing plate shows [the nine official attempts by `agent-1`](../official/results.json). The [methods](methods.md#official-results) describe the team’s two other entries. The first usable pillar appeared at 10.28 s on the scoring meter. The point ranges for time and measurement error come from the rounded pillar score and timing bounds. All microscope images in the film come from practice.

Diogo Aguiam and Joana Santos at INL supplied Virtual SEM. We adjusted display contrast and enlarged parts of the recorded images. The cuts and pauses follow the explanation. GPT-6.3 Astra drafted the narration. Chatterbox generated the voice at its original speed.

## Narration

**00:00.400**  There's a broken wire on this simulated chip. Where would you look first?

**00:05.600**  This is a practice replay. Watch the vertical wires about a third of the way down.

**00:11.933**  The microscope starts out of alignment. We reset the stage, check the beam and find where two wire patterns meet. A touch alarm would stop the search.

**00:22.500**  Count the stripes on the right. On the left, there's a second set running horizontally. They're almost invisible.

**00:30.200**  The spacing of intact wires gives us a signal we can measure. We vary focus and stigmation, then use the stronger signal to reshape the beam.

**00:41.333**  Watch the left as we return to the same focus setting. The fine wires reappear. The chamber pressure changed a little too.

**00:50.200**  Back in the wide view, look just right of center. See the dark spot on one wire?

**00:57.067**  Up close, a half turn swaps the broken ends. We slide the rotated image into alignment. Half that shift points to the middle of the gap.

**01:07.367**  The simulator accepted that position. The search took about twenty-six seconds, including setup and cleanup.

**01:14.900**  All nine practice answers passed in this sweep. Fixed rules check image quality without a language model.

**01:22.333**  On another chip the break is visible, but the simulator rejected the image. It wasn't sharp enough.

**01:29.400**  In official scoring, one operator passed all nine tasks with zero touch alarms. We scored eight thousand nine hundred thirty-six point nine two out of nine thousand.

**01:41.200**  Pillar angle cost us the most. After focus and stigmation recovery, the first usable pillar appeared over ten seconds of scored meter time in. There, time cost us more points than measurement error.
