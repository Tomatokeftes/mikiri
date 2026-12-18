# Finding the court

`mikiri/courtfind.py` proposes the court calibration from the painted lines,
so that the four clicks are a fallback and not a precondition. It is a
proposal: it is drawn over the video and stored only when the user accepts
it. This page is what it does, what was measured, and what it refuses.

## Why it exists

Everything tactical waits on the court: positions in metres, the player at
the other end, rallies, and the test that tells a broadcast's main camera
from its close-ups (`segments.court_visibility`). Until now the court had to
be clicked first, and on one benchmark clip it could not be clicked at all,
because its near corners are below the bottom of the picture and every preset
starts from them. Two of the manifest's calibrations had been fitted to the
lines by hand for that reason. This does that fit without the hand.

## One frame

1. **Ridges.** A tophat over grey finds pixels brighter than their
   neighbourhood by a line's contrast; the result is thinned to one pixel.
   Thinning matters: a line near the camera is a dozen pixels wide, and
   before it three of a family's eight places went to the same sideline.
2. **Lines.** Hough segments are merged into long lines and kept only where
   paint lies under at least half their length, which is what removes a row
   of heads bridged by the Hough gap.
3. **Floors.** Lines are grouped by the colour on both sides of them. A
   broadcast frame has about two hundred lines and a dozen of them are the
   court's; the rest are advertising boards, the net tape and the stands, and
   they have different things beside them. Lightness counts for little in the
   comparison, because one floor has glare in the middle and shadow at the
   edges.
4. **Families.** Within a floor, the two largest sets of lines sharing a
   vanishing point, kept homogeneous so that cross lines seen square-on,
   which meet at infinity, are a family like any other.
5. **Hypotheses.** Two lines from each family bound a quadrilateral. A court
   has five lengthwise lines and six cross lines, so the quadrilateral could
   be any of 10 x 15 pairs of them, either way round: 300 homographies, each
   scored by how many of the whole court's line samples land on a line of the
   right family, less half of those that land on nothing.
6. **Refinement and ranking.** The best ten are slid until their lines sit on
   the ridges, then ranked by `court_visibility` against the frame's own
   pixels: the same measure the segmenter uses for a clicked court.

Three things the first versions got wrong, each of which is now a comment at
the line that fixes it:

* Scored against the ridge mask alone, the best court on every frame was one
  folded flat onto the net tape, every sample on paint. Hypotheses are scored
  against lines of the matching direction, and a court with a corner behind
  the camera is thrown out.
* Ranked by that family score across floors, a floor of dense advertising won.
  The final ranking is against pixels.
* A court's far corners are over the horizon from eye level, so two fits a
  pixel apart on every visible line had corners hundreds of pixels apart.
  Courts are compared, and refined, on the lines that are in the picture.

## One frame is not enough, measured

On 24 frames from each benchmark clip (2026-11-26), with the manifest's
fitted calibrations as the reference:

| Clip | Right on a single frame | Line share when right | Best wrong fit covering the court |
| --- | --- | --- | --- |
| `lindan_rally` | 20 of 24 | 0.66 to 0.72 | 0.59 to 0.61 |
| `lindan_source` | about 11 of 24 | 0.50 to 0.71 | 0.60 |
| `momota_lindan_broadcast`, game one | 7 of 7 court frames | 0.89 to 0.90 | none; close-ups score under 0.2 |
| `doubles_lee_yoo_fu_zhang` | 20 of 24 | 0.72 to 0.86 | 0.59 to 0.66 |

The ranges overlap. A court's lines are evenly enough spaced that a copy laid
one line off still finds paint under most of its own, and from eye level, with
the far half hidden behind the net, there is little else to contradict it. No
threshold on one frame separates right from wrong.

A second measure was tried and removed: the share of the paint inside the
fitted court that the model accounts for. It scored the wrong fits higher
than the right ones on the doubles clip (0.96 against 0.85), so it is not in
the code.

## The vote

`find_court` samples twenty frames across the trimmed range. A frame votes
when its best court covers at least half the model and finds at least half
its lines. Votes are clustered by `court_distance` at 1.5% of the frame
height; right answers sat one to three pixels apart frame to frame and the
nearest wrong one thirty-four. A court is proposed when at least three frames
found the same one and it has at least twice the votes of the next. It is then
refitted on the median of up to nine of its frames, which has the court and
not the players, and must find 0.6 of its lines there.

Measured on the same day, twenty frames a clip:

| Clip | Voting | Agreeing | Rival | Line share | From the manifest |
| --- | --- | --- | --- | --- | --- |
| `lindan_rally` | 20 | 18 | 1 | 0.71 | 2.1 px RMS, 3.5 cm |
| `lindan_source` | 11 | 8 | 1 | 0.73 | 1.8 px, 3.2 cm |
| `momota_lindan_broadcast`, game one | 14 | 13 | 1 | 0.91 | 1.4 px, 1.5 cm |
| `doubles_lee_yoo_fu_zhang` | 20 | 15 | 2 | 0.88 | 7.9 px, 8.3 cm |
| `doubles_club_hall` | 20 | 19 | 1 | 0.85 | no manifest calibration existed |
| `jump_smashes_phone` | 2 | 1 | 1 | refused | |
| `jump_smash_behind` | 1 | 1 | 0 | refused | |
| `side_on_smash` | 2 | 1 | 1 | refused | |

Twenty frames take 18 to 27 s on the broadcast clips and about 76 s on the
hall recordings, whose floors carry more lines.

On the doubles clip the proposal and the manifest disagree by more than
elsewhere, and the proposal is probably the better of the two: on the same
frame the manifest's calibration finds 0.67 of its lines and the proposal
0.84. The manifest is left as it was, because the doubles tracking figures
were measured with it, and says so.

The club hall is the clip this was most needed for and the one with no
reference. What stands in for one is a check the fit never used: the model's
net line runs through the bases of both posts. That is one overlay read by
eye, not a measurement in centimetres.

## Six frames from other footage

Six frames captured from public videos on the same day, one each, as a look
at views the benchmark does not have. These are single frames, so they test
`detect_court` and not the vote, and they have no reference: the verdicts are
the assistant's reading of the overlay.

| Frame | Line share | Coverage | Read by eye |
| --- | --- | --- | --- |
| World Tour broadcast, raised behind | 0.87 | 1.00 | on the lines |
| Tournament stream, raised behind | 0.89 | 1.00 | on the lines |
| Three courts from overhead | 0.91 | 1.00 | on the lines of the centre court |
| Club hall, glossy wooden floor, low diagonal | 0.59 | 0.99 | wrong |
| Sports hall, white lines on pale wood among other sports' | 0.42 | 0.33 | wrong |
| Club hall, stretched portrait recording | 0.83 | 0.32 | wrong, a third of a court |

The three right ones are the views the benchmark already had most of. The
three wrong ones would not have voted, or would have voted alone: two fall
under the coverage bar and the third is one hundredth under the share bar,
which is closer than a bar should be asked to hold. The glossy wooden floor
is the kind of hall this does not work in yet.

## What it refuses, and what it cannot know

* **No agreement.** Fewer than three frames on one court, or a rival with
  more than half the winner's votes. The reason is returned and shown.
* **A court mostly out of the picture.** Under half the model in frame, a
  third of a court is enough to draw one on a row of floor seams.
* **A moving camera.** Its frames do not agree, which is the right answer:
  one calibration could not serve it.
* **A floor shared with other sports' lines**, and low-contrast lines on
  pale wood. Neither hall here produced a fit above 0.6.

What no vote catches is a wrong court that every frame agrees on. Nothing
measured here did that, and nothing here proves it cannot happen, so:

* the result is a proposal, drawn in blue over the video with a bar asking
  whether it is the court, and it is stored only on "Use this court";
* the bar says to check the lines against the paint on more than one frame,
  and that sentence is never hidden;
* a calibration that came this way carries `source: "detected"` and the
  figures it rested on, and the Court calibration dialog says so.

## What a detected calibration does not include

The net-post tops. Camera height, the off-plane ankle correction and heights
in metres still need the two post clicks, and the status line says so on
acceptance. Finding the posts is the obvious next step and is not done.

The four stored points are the rectangle of court lines covering the most of
the picture with every corner in it. That choice is for the uncertainty
model, which propagates position error from the calibration points as if
they had been clicked: chosen by area on the court instead, the eye-level
clip's four points were the far half of the court, squeezed into a strip
behind the net.

## Not done

* Running it unasked. The segmenter still treats an uncalibrated broadcast
  as one stretch and tracks every frame. The proposal could feed
  `court_visibility` without being stored as the calibration, which would
  close that gap, but a wrong court there would exclude real play, and that
  needs its own measurement first.
* Halls with glossy or multi-sport floors.
* The net posts.
* A reference for the club hall in centimetres.
