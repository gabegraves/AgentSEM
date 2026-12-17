# Finding a broken wire in a simulated SEM image

Gabe Graves and Sven Voigt · AgentSEM · Challenge 3.2

[Film](AgentSEM.mp4) · [English captions](AgentSEM.vtt) · [Methods and results](methods.md)

## What the film shows

The opening previews [scan 8](../practice/track-crack/08.png). The search begins with [the survey](../practice/track-crack/01.png). Compare [scan 2](../practice/track-crack/02.png) and [scan 6](../practice/track-crack/06.png) at the same focus offset. The change in the fine-wire signal measures the visibility of a periodic pattern. Only the position from the [final scan](../practice/track-crack/10.png) was graded.

The [selected practice sweep](../practice/timing.json) took 179.50 seconds across nine starts. A [later build](../comparison/outcomes.json) failed on a different chip. The [rejected view](../comparison/rejected.png) belongs to that second practice test.

The closing plate shows [the nine official attempts by `agent-1`](../official/results.json) with later controller builds, and the [methods](methods.md#official-results) describe the team’s two other official entries. The position error of about nine nanometers is an estimate from the rounded score and timing bounds. The film shows only practice images because all teams receive the same official specimens.

Diogo Aguiam and Joana Santos at INL supplied Virtual SEM. We adjusted display contrast and enlarged parts of the recorded images. The cuts and pauses follow the explanation. GPT-6.3 Astra drafted the narration. Chatterbox generated the voice at its original speed.

## Narration

**00:00**  One of these wires is broken. Take a moment and see where you'd put the microscope for a closer look.

**00:10**  Look at the vertical wires, about a third of the way down. Would you spot it from here?

**00:16**  This first scan of the simulated chip looks almost empty. But over on the right, two sets of wires meet. That's where our program goes first.

**00:26**  On the right you can count the stripes. On the left, there's a whole set of horizontal wires that you can barely see.

**00:35**  The program tries two focus settings and changes the shape of the electron beam. It uses the spacing of the clearer stripes to make a correction.

**00:45**  Watch the left side as we go back to the original focus setting. Now you can see the fine wires too.

**00:54**  Here's that wide view again. Compare each wire with its neighbors. See the dark spot, just right of center?

**01:04**  Up close you can see both ends. The program rotates the scan and uses the symmetry of those ends to locate the middle of the gap.

**01:14**  The simulator accepted that position. The whole search took about twenty six seconds, including the time we spent opening and closing the session.

**01:24**  That was one of nine accepted answers in this practice sweep.

**01:30**  On another chip, you can still see the break. This time the simulator said the image wasn't sharp enough.

**01:37**  With later versions, our agent had one try at each official task. All nine passed. We scored eight thousand nine hundred thirty six point nine two out of nine thousand.

**01:49**  The pillar angle cost us the most. Just getting a clear view took time. Between the electrodes, we missed the particle center by about nine nanometers.
