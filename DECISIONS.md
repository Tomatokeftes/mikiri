# Decisions

Every non-obvious choice made while building Mikiri, and why. Ordered roughly
by how much they affect you.

## A rally's winner is whoever serves next, and the score is allowed not to start at 0-0

The tactical module's first real output is `match.py`: who served each rally,
who won it, and the score, from the serve alternation and nothing else. The
choices in it that are easy to undo by accident:

* **The starting score is unknown until the user gives it, and the chain
  works anyway.** The obvious design assumes 0-0 and lets the user correct
  it. That would make every parity check on a clip that starts mid-game fail
  at the first serve, which is a contradiction the footage does not contain.
  So without a start the chain reports *points won in this clip*, and the
  service-court check runs relatively: the first serve by each side fixes
  where that side's parity sits, every later serve by that side tests it.
  One free serve per side is the whole cost, and a missed rally is still
  caught by the first serve after it by the side whose count is off.
* **After a parity mismatch the anchor moves to the observed court.** A
  missed rally flips one side's parity for the rest of the clip, and without
  re-anchoring every later serve by that side would raise the same question
  again. One missing rally, one question, at the first serve that exposes it.
* **A derived fact takes its weakest input's label, and is never
  `confirmed`.** A winner read off an unreviewed serve is `auto`; a score
  with one `auto` outcome in it is `auto` however many confirmed ones sit
  beside it; a chain of confirmed facts yields `inferred`, because only a
  person confirms. The headline is withheld while any counted outcome is
  `auto`. This is the amended rule made mechanical: nothing undefendable is
  printed as fact, and the queue -- not a threshold -- decides what to ask.
* **An unknown link breaks the tally rather than being bridged.** A rally
  with no contacts has no server, so the previous winner is withheld and
  every later score with it, while the parity checks restart from the next
  serve by each side. Carrying the count across an unknown outcome would be a
  guess about who won, and the chain would then test later serves against a
  guess.
* **Rallies are bouts of play by either side; footwork bouts stay the
  subject's.** `segment_bouts` gained an `others` argument rather than a
  second function. The biomechanical figures follow one player by design
  (docs/rally.md says so); a rally is over when nobody is playing, and the
  opponent's contact is proof of play in the second the subject stands still
  under a clear.
* **Confirmations are keyed by a frame inside the rally, not by rally
  index.** The rallies are re-segmented whenever the trim or the court
  changes, and an answer must survive that.

Two things were tried and rejected. Deriving the server from the players'
positions alone -- the receiver stands still in the diagonal court, the server
is closer to the short service line -- because a flick serve and a deep return
of serve put the players in the same places, and the first detected contact is
at least a measurement. And treating a run of consistent parity checks as
evidence strong enough to promote `auto` outcomes to `inferred`: it is
corroboration, and the summary reports it as such, but a missed serve on
both sides of a rally is consistent with everything, and the amended rule says
a person settles it, not a coincidence.

## The side of the net is a player's identity

Two players are now tracked, and the second one is identified by nothing but
which half of the court their feet are in. That sounds like a shortcut and is
the opposite: in singles nobody ever crosses the net, the calibrated court
already says which half any detection stands in, and a constraint that is
never violated is stronger than any appearance model, which is violated
whenever two people wear the same kit. So `tracking.py` runs one
`PersonTracker` per side and each one refuses, outright, a detection from the
other side, and a far-side tracker refuses any confident pose whose ankles
map more than a metre into the near half. The margin is there because ankles
sit above the floor and a low camera pushes a net-side position out by up to
about that much; the refusal returns an empty frame rather than the pose,
because a confident pose on the wrong side is a confident pose of the *other*
player, and writing it into this track is exactly the corruption the
constraint exists to prevent.

The refusal is one-directional on purpose, and this was learned the hard way:
a jump lifts the ankles up the image, and a floor homography reads that as
metres away from the camera. A near-side player mid-smash, filmed from behind
at head height, maps five metres up the court and well past the net, so a
symmetric check would throw away the one movement the app exists to measure.
A far-side player can never map into the near half that way. From behind the
baseline, far-to-near is the only direction that can be policed per frame;
the near side is held by detection-time filtering, and by the box refusing to
shrink onto a much smaller person.

Several things follow, and each was a choice:

* **Two players need the court.** Without a homography there is no side, and
  two trackers with nothing to tell them apart would swap at the first
  crossing. The run modal offers the other player only when the court is
  calibrated, and both the session and the pipeline refuse otherwise. The
  fallback of "track two people by overlap and hope" was rejected because it
  produces tracks that look right until they are silently wrong.
* **The subject stays the subject.** The person the user clicked is track 0
  and still the only one the biomechanics run on; everyone else is an
  `other` with a side, in the result, the `.npz` cache (version 5) and the
  project file. Corrections and the left/right swap apply to the subject
  only: the swap says how the camera sees *that* player, and a player facing
  the other way is seen the other way round.
* **A far-end player's track is expressed in their own frame.** Every
  footwork figure -- zones, the base, the coverage shape -- assumes the player
  defends `y = 0`, so a far player's court positions are turned half a turn
  (`court.flip_end`) before any of it is computed, and turned back for the
  shared map. That also applies to the subject when the user clicks the far
  player, which used to produce a track whose zones were all "far".
* **Doubles is a phase, still.** A side holds a list of trackers, the subject
  is whichever the user clicked, and nothing assumes one person per side.
  What is missing for doubles is telling partners apart *within* a side,
  which needs appearance and continuity; the side constraint bounds that
  problem but does not solve it.

The umpire was the other lesson. He sits on a high chair beside the far net
post: large, still, confidently posed, with his feet on a footrest that maps
them into the far half, and with the opponent hidden behind the near player
in the first frame he was the only far-side candidate. A tracker holding him
is never lost, so it never re-seeded, and the first two-player run tracked
him for a third of the rally. The fix is a preference rather than a rule:
someone standing between the sidelines outranks someone beside the court,
both at seeding and whenever the current target is itself beside the court.
The chair is beside the sideline by nearly a metre; a player is outside it
only for the instant of a lunge, and never while the other candidate is
standing on the court.

Three more things surfaced while building it. The court outline was reaching the
tracker in video pixels while the tracker worked on a downscaled frame, so on
a 1080p clip downscaled to 1280 the court sat a third too far right and down
and the restriction had been working by accident; it is now scaled with the
frame, and the homography composed with the same scaling. The "on the court"
test itself was a pixel margin around that outline, and from an eye-level
camera the whole far half is a few dozen pixels tall, so the margin that
admits a lunge at the near end admitted the stands at the far end: the first
two-player run on the Lin Dan rally tracked a spectator whose feet map to
ninety metres up the court for the whole clip. With a homography the test is
now made in metres (`CourtGeometry`), with a looser allowance beyond the far
baseline because a metre there is inside the keypoint jitter, and a point
above the horizon is not on the floor at all. And a single pose call now
carries every tracked box, which is how RTMPose is meant to be used and is
why the second player costs a crop, not a second pass.

## A second module, and an amendment to the rule that governs both

Mikiri answers "how well did you move". It cannot answer "what did you play and
did it work", which is the question most players actually ask after a match, and
which is about shot selection and where points went rather than joint angles.
So it gains a tactical module: two or four players, rallies, shots, points and
trends. `docs/tactical.md` is the design; `docs/roadmap.md` Phase 4 always
planned it, and `docs/feature-roadmap.md` argued against it in between.

That middle document was not wrong so much as aimed elsewhere. Its case against
shot classification -- smash, clear and drop share overhead kinematics and
separate on racket face -- rests entirely on cross-player studies, and it was
applied to an app whose stated premise is the player against themselves. Two
things break the argument at amateur level. Disguising a drop as a smash is an
elite skill, so the kinematics that converge at the top do not converge for a
club player. And a classifier needs a correlate rather than the causal
variable, which is what makes it a population claim: within one player,
racket-face choice tracks backswing depth and wrist speed reliably enough,
while across players it does not.

What actually unlocked it was noticing that withholding had been the only
enforcement of the app's central rule because there had never been anyone to
ask. With a person in the loop there is a third outcome between reporting and
hiding, so the rule becomes "never report what the measurement cannot defend;
when the user can settle it, ask instead of hiding". `Stroke.evidence` already
records why a shot is or is not named -- it becomes the queue rather than the
excuse. The price is that every tactical fact carries how it was established
(`confirmed`, `inferred`, `auto`) and no headline rests on `auto` alone.

Three consequences that are easy to get wrong later:

* **The review queue is built from contradictions, not from confidence.**
  Badminton is rigid enough to check itself: contacts alternate between sides,
  the server's own score decides their service court, the next server won the
  last rally, scores move by one for one side, and nobody crosses the net. Run
  the chain and the errors localise themselves. A confidence threshold produces
  a long queue of items that were fine and misses the confident mistakes, which
  are the dangerous ones. The same chain identifies the warm-up for free: it is
  the stretch that looks exactly like play and never closes a rally.
* **Events are owned by a side of the net, not by a player.** Player
  attribution is a separate field that singles fills in from court geometry for
  nothing. This is the only reason doubles is a later phase rather than a later
  rewrite, and doubles is a real target -- it is also where the app can be
  strongest, because doubles tactics are formation and rotation, which are
  court-position questions, and court position is the best measurement we have.
* **The video reader seeks only for a long jump.** OpenCV's frame-number
  seek lands tens of frames off on variable-rate phone clips, so the reader
  has always read in order and reopened from the start to go back, which is
  exact. On a 55-minute broadcast that is twenty seconds a frame and a black
  viewer. A jump over 7500 frames now seeks to sixty frames before the target
  and reads the rest in order; on the broadcast this is identical to the
  in-order frame and sixty to two hundred times faster. Anything shorter,
  which is every phone clip, stays on the exact path, and the tracking
  pipeline reads in order regardless. The frame cache is filled ahead only to
  a budget on opening, for the same clip's sake: the whole of it would be
  eight gigabytes of JPEGs.
* **A frame that does not show the calibrated court is excluded before its
  motion is read, and the court's own painted lines decide it.** On the
  Momota v Lin Dan broadcast the motion segmenter had it backwards: a face
  filling the frame in a close-up moves more pixels than two small players
  on the wide shot, so the close-ups read as play and the rallies as rest.
  With the court calibrated, every frame is scored by the share of sampled
  points on the court's lines that are a bright line between darker flanks
  where the calibration projects them (two pixels of tolerance, because a
  four-corner calibration on a real lens puts an interior line a pixel or
  two off). Wide shots of that broadcast score 0.52, close-ups and the crowd
  0.00 to 0.03; frames under half the clip's best score are excluded, 132 s
  of the user's 279 s range. The method stands down when even the best
  frames find under a quarter of the lines, so a wrong calibration cannot
  turn a clip into nothing. It needs no cut: a slow zoom fails it the same
  way. Without a calibration the motion segmenter runs alone and on such
  footage is still wrong.
* **Broadcast footage gets no segmenter of its own; it gets the court test
  made compulsory.** The open question was whether a directed broadcast
  needs a different model from the one tuned to phone clips. Game one of
  `momota_lindan_broadcast` -- 21-8, frames 10650 to 39100 -- answers no,
  with the court fitted to its painted lines rather than clicked. Every
  frame of the wide shot scores 0.87 to 0.91 of the lines and every
  close-up, replay, crowd shot and advert scores 0.00 to 0.09, with nothing
  between: one measurement separates the two kinds of footage completely,
  and the director's own cuts then land the 29 points as 31 court-visible
  stretches at an 11.5 s median. A second model would be a second thing to
  calibrate for no gain. What the broadcast did change is that the court
  test stops being optional: above ten camera cuts with no calibration the
  clip is not split at all, because there motion is not weak evidence but
  inverted evidence, and a confident wrong answer is worse for the user
  than none. Ten is a count and not a rate, because a rate over a short
  clip is one event -- a twelve-second screen recording with a single cut
  scores 4.85 cuts a minute against the broadcast's 2.48 -- while the
  counts separate cleanly: 0, 0, 1 and 3 across the single-camera clips
  against 47 in nineteen minutes of broadcast. The refusal costs inference
  (100% of the frames tracked instead of 65%) and buys the rallies back at
  full rate; calibrating the court costs four clicks and takes it to 40%,
  which is what the note says.
* **Motion is scanned over the whole frame, not the court.** `scan_motion`
  can take a court mask, and the obvious use is a moving crowd behind the
  court. Measured on the twelve minutes of `lindan_source`, the whole-frame
  scan splits the clip into 45 stretches of play at a 10.3 s median, and the
  court-masked scan finds no contrast to split on and returns one stretch.
  The crowd did not defeat the split; the court alone lacked the contrast.
  The mask stays available and unused until a clip shows the opposite.
* **Frames are labelled, never deleted.** Clip segmentation into not-badminton,
  no-play, warm-up, rally and interval lets each consumer choose: tactics take
  rallies only, work density needs the rests, the tracker runs across
  everything at a reduced rate so identity survives, and the warm-up -- useless
  for tactics -- is the best training data in the clip for a per-player
  classifier, being repetitive, unpressured and undisguised.
* **Two contacts the shuttle could not have travelled between are not two
  contacts.** The largest source of invented contacts on broadcast footage is
  the receiver, not the hitter: while one player swings, the other splits,
  lifts the racket and lunges, and on a player 160 pixels tall that reaction
  clears the detection bar a fifth of a second after the real hit. No signal
  from one player's own arm can tell that from a swing. The court can, and it
  is already calibrated: the shuttle has to cover the distance between the two
  players in the time between the two peaks, and above 40 m/s averaged over
  the flight it cannot. That bound is set well clear of the fastest credible
  smash on purpose, because this rule deletes a detection and may only delete
  an impossible one; a merely surprising pair survives and becomes a question.
  On game one of the broadcast it rejects 65 peaks of 515 -- five of them two
  contacts on the same frame with the players nine to eleven metres apart --
  and takes the chain from 21.5 to 17.6 shots a rally. The alternation
  recovery is held to the same test, because otherwise the two rules fight:
  rejecting the reaction leaves a same-side pair, and the best peak between
  them is the reaction just rejected.
* **The court map is drawn per rally, and its heat is a count.** It used to
  stamp one translucent disc per tracked frame and stroke a path through every
  one. On forty seconds that is a heat map; on nineteen minutes it is eleven
  thousand discs saturating to a solid red sheet under a white mesh, rebuilt
  on every frame of playback, which is what made playback slow. The density is
  now binned into quarter-metre cells, normalised to the 98th percentile of
  the visited cells so one long stand at the base cannot flatten the rest,
  coloured green through yellow to red, and cached. The default range is the
  rally under the playhead, because patterns live inside a rally and the whole
  clip is the average of thirty of them; the panel says which it is drawing,
  since the figures beside it are always the clip's.
* **Which hand a player holds the racket in is asked, never guessed.** Every
  contact on a side is found from that side's hitting arm, and until now
  every player but the subject was detected right-handed with nothing in the
  UI admitting it. Badminton has a lot of left-handers: the far player of
  `lindan_rally` is one, and *both* players of the benchmark broadcast are.
  The obvious estimator -- the racket wrist is the faster one at the swings
  -- was measured on those four players and is a coin flip: it votes left on
  47% to 55% of each player's sixty fastest swings, and whole-clip peak wrist
  speed picks left for all four, so it reproduces its own bias rather than
  separating the hands. The pose model's left and right are stable enough to
  build on (its shoulder order flips 1.4 to 6.9 times per hundred frames and
  follows the player's facing), so the failure is the signal: at the 160 to
  420 pixels of body height this footage gives, the balance arm swings about
  as fast as the racket arm. Under the amended rule that leaves asking, so
  the hand is the review queue's first question per side, stored per side of
  the net like every other event, and editable afterwards in the project
  panel with an unanswered one labelled "assumed". On the broadcast,
  answering both as left cut the chain's questions from 244 to 188 and made
  serve parity testable on 28 of 32 rallies instead of 17.
* **A sentence that explains a number is hidden by default; a sentence that
  withholds one is not.** The panels had grown a subtitle each, a paragraph
  under most and a two-sentence help line, and the user's verdict after the
  first hands-on session was "far too much text -- I want the numbers".
  Deleting the prose was not an option, because much of it is the app saying
  what it refuses to measure, which is the rule the whole thing is built on.
  So the sentences were sorted rather than cut: what a measurement will not
  say stays on the page, always, and what merely explains how a number was
  reached moves behind one switch in the header and onto the element's own
  `title`, so a hover answers one question without turning the rest back on.
  One switch and not a per-panel toggle, because a reader who wants the
  explanations wants them everywhere and a reader who does not wants them
  nowhere.

It stays local, offline and free. The comparable commercial product meters
automatic tracking by the minute and sells a manual tagger as the cheaper path,
which is a fair reading of where the difficulty actually is; we take the same
architecture without the meter, and accept a manual cold start as the price.

## Renamed from JumpLab to Mikiri

The app outgrew its name once movement profiles arrived and footwork, racket
and shuttle tracking became the plan (`docs/roadmap.md`). Mikiri (見切り) is
the badminton term for reading the shuttle's flight, which is what the app
does frame by frame. The rename is complete and mechanical: package
`mikiri`, command `mikiri`, app home `%LOCALAPPDATA%\Mikiri`, environment
variable `MIKIRI_HOME`, project files `<video>.mikiri.json`. Old
`.jumplab.json` project files still open (the file browser lists them and
the loader accepts them); nothing else from the old name is kept.

## The demo video was missing, so Mikiri ships a synthetic one

The brief says a demo clip is in `./demo/`. The folder did not exist, and no
phone footage of a badminton jump was found on this machine (the only 30 fps
videos nearby were a Remotion render and a meme). Rather than stop, Mikiri
generates its own demo: `mikiri make-demo` renders a proportionate side-on
humanoid performing split step, load, jump smash, landing and recovery
(`src/mikiri/demo.py`). It writes `demo/demo.mp4` and `demo/demo_truth.json`
with the exact joint positions and event frames.

Consequences:

* The clip is stored landscape with a 90 degree display-rotation tag, like a
  phone held upright, so rotation handling is exercised for real.
* The real RTMPose models detect and track the figure well in standing, flight
  and landing frames (about 15 to 25 px median error on a 730 px athlete) but
  lose the legs in the deepest crouch. That is imperfect tracking of exactly
  the kind the correction tools exist for, so the integration test tolerates
  it (events within 6 frames of truth, angles sane where confidence is high).
* A `synthetic` pose backend replays the ground truth. The fast unit tests and
  the Playwright UI test use it so they are deterministic and independent of
  model downloads and CPU speed. The integration test uses the real rtmlib
  backend.
* When you drop your own clip anywhere nothing breaks: the tests only need
  `demo/demo.mp4` to exist, and it regenerates itself. Point the app at any
  video to analyse it; put a clip in `benchmarks/` only when something should
  be measured against it repeatedly.

## Python 3.11 via uv, versions pinned to what was verified

The machine only had Python 3.13, so `uv` fetched CPython 3.11.15 and the
project virtualenv was built with it. `pyproject.toml` and `requirements.txt`
pin exactly the versions that were installed and tested together on Windows 11
(numpy 2.4.6, opencv-contrib-python 5.0.0.93, onnxruntime 1.29.0, rtmlib 0.0.16,
mediapipe 0.10.35, fastapi 0.141.1, uvicorn 0.52.4, scipy 1.17.1, imageio-ffmpeg
0.6.0, playwright 1.62.0, ruff 0.16.5). `requires-python` is `>=3.11`; the
same pins were also installed into a venv made from the system Python 3.13.3
(`pip check` clean, fast test suite passing), so either interpreter works.
The uv-managed interpreter lives under `%APPDATA%\uv\python`; if a policy
blocks executables there, recreate `.venv` from a normally installed Python
(README, Troubleshooting).

`opencv-contrib-python` is listed instead of `opencv-python` because mediapipe
requires the contrib build; rtmlib pulls both and pip resolved the pair without
conflicts (`pip check` clean).

mediapipe 0.10.35 was chosen over the brand new 1.0.x line because the
PoseLandmarker task API is the documented, stable one and the wheel metadata is
identical.

## Halpe-26 keypoints, not COCO-17

The brief requires ankle angles. COCO-17 has no foot points, so the ankle angle
cannot be measured. Halpe-26 adds big toes, small toes, heels, head top, neck
and hip centre, is what the RTMPose `body7` models emit natively, and is what
Sports2D uses. MediaPipe's 33 landmarks are mapped onto Halpe-26 (mapping in
`docs/angles.md`) so the rest of the app is backend-agnostic.

## Angle conventions

Joint angles are included angles (180 = straight) because that is what
Kinovea users expect and what the brief's "0 to 180" acceptance check implies.
Shoulder is the arm-trunk angle (0 hanging, 180 overhead). Ankle is knee-ankle-
big toe. Trunk lean is unsigned from vertical, with a separate signed column
because the sign only means "forward" once you know which way the athlete
faces. Segment angles (nice-to-have) are reported with y up so 90 = vertical.
Full definitions and a sketch are in `docs/angles.md`.

## rtmlib is driven directly, with an app-level tracker

rtmlib's own `PoseTracker` re-assigns ids greedily by IoU and has no notion of
"the person the user clicked". Mikiri constructs YOLOX and RTMPose itself and
wraps them with `PersonTracker` (`src/mikiri/tracking.py`): detect on the
first frame, pick the box under the click (or the largest), then run the
detector every N frames (default 4, setting `det_every`) or immediately when
the tracked pose becomes weak, matching detections to the target by IoU and
otherwise re-anchoring on the box implied by the previous pose. The same
tracker sits on top of MediaPipe (which detects everyone itself) by choosing
the returned person that overlaps the target. Detection is the expensive part
on CPU (0.3 to 0.5 s for YOLOX-m at 640 px versus 30 to 60 ms for RTMPose-m),
so detecting every fourth frame roughly triples throughput.

The detector score threshold defaults to 0.5 instead of rtmlib's 0.7: crouched
or blurred athletes are otherwise missed, and the identity matching filters
false positives anyway.

A weak pose never moves the tracking box. The first version rebuilt the box
from whatever keypoints passed the threshold; during the demo's deep crouch
that was two or three points, the box collapsed to zero size, RTMPose then
returned the same garbage for every remaining frame and no detection could
ever match a zero-size box again. Now a box is only rebuilt from a pose with
at least 8 confident body keypoints and a mean confidence above the threshold,
must keep at least 40 % of the previous height, degenerate boxes are rejected,
a lost target is re-matched by centre distance, and after 12 weak frames the
tracker accepts the largest detected person. Frames with a weak pose are
flagged `lost` in the UI (red ticks on the timeline) and in `angles.csv`.

ONNX Runtime's default of one intra-op thread per logical core is a
pessimisation for these small models on a many-core CPU: on this 32-core
machine the pose crop took 32 ms with the default and 10 ms with 16 threads
(the detector barely moves: 91 versus 83 ms). rtmlib creates its sessions
without options, so `RTMLibBackend` wraps `onnxruntime.InferenceSession`
while the models are built (under a lock, restored afterwards) and applies
`ort_threads` from Settings: 0 means auto, `min(16, cores)`, which changes
nothing on an 8-core laptop. With that, tracking the 1080p screen recording
runs at about 95 ms per frame end to end (decoding, downscaling, detection
every fourth frame, pose), so a 5 s clip at 240 fps (1200 frames) takes
about two minutes. The `lightweight` mode is faster still for a first look.

## Where models live

Downloaded models go to rtmlib's own cache
(`~/.cache/rtmlib/hub/checkpoints`, or `TORCH_HOME`), so anyone who already ran
Sports2D reuses the same files. Settings let you point at local `.onnx` /
`.task` files or another folder, and disable downloading entirely. The Run
dialog shows what is present and where the rest would come from; that download
is the only network access in the app.

## Rotation metadata

OpenCV 5 auto-rotates frames by default and exposes the angle in
`CAP_PROP_ORIENTATION_META`. Mikiri explicitly turns auto-rotation off, reads
the angle, falls back to parsing the bundled ffmpeg's `displaymatrix` output
when OpenCV reports nothing, and rotates frames itself. If an OpenCV build
refuses to disable auto-rotation, the reader notices (`CAP_PROP_ORIENTATION_AUTO`
stays 1) and skips its own rotation so frames are never rotated twice. The
convention was verified empirically: a phone-style `rotate=90` tag equals
`displaymatrix: rotation of -90` and needs a 90 degree clockwise rotation.

ffmpeg 7 ignores the legacy `-metadata rotate=` when muxing, so the demo clip
is tagged by remuxing with `-display_rotation`.

## Frame index is the primary key, and the reader never seeks

`time_s = frame / fps` everywhere. Frame counts and fps come from OpenCV, with
ffmpeg as a fallback when they are missing or absurd. This is deliberate for
WhatsApp-style re-encodes with odd timestamps.

The screen recording in `benchmarks/` showed why this matters more than expected:
it is variable frame rate (7 to 17 ms between frames while the phone UI is
on screen, then about 27 ms), and OpenCV's `CAP_PROP_POS_FRAMES` seek turns
the requested index into a timestamp with the average rate, landing about 50
frames late. A trimmed run therefore analysed the wrong frames and the UI
displayed the wrong frame for uncached indices. `VideoReader` now never
seeks: forward reads grab through the intermediate frames, backward reads
reopen the file and grab from the start, so an index always means the same
picture on every container. To keep that cheap, opening a video starts a
background job that decodes the clip once into the JPEG cache (a 2 minute
1080p HEVC clip takes about half a minute) and corrects the frame count if
the container lied. `tests/test_video_tracking.py` pins this down on the
synthetic clip and, when present, on the real one.

## Frames are cached as JPEG, never held in RAM

The processing loop decodes sequentially, downscales for inference (default
longest side 1280) and writes each frame once to a per-video JPEG cache at the
display size (default 1280, setting `frame_cache_longest`). Scrubbing serves
JPEGs from that cache; frames not yet cached are decoded on demand and cached
then. Pose results are cached as `.npz` keyed by video identity, trim range,
selection point, downscale and model, so re-running the same range is instant.
The cache lives under `%LOCALAPPDATA%\Mikiri\cache` (or `MIKIRI_HOME`).

## The project file embeds the raw keypoints

Reopening must be instant even if the cache was cleared or the file moved to
another machine, so `<video>.mikiri.json` embeds the raw tracked keypoints
(rounded to 0.01 px; about 1 MB for 1200 frames). Corrections, swap L/R and
smoothing are stored as parameters and re-applied on load, never baked in.
Opening a video that already has a project next to it loads that project.

## Corrections refer to displayed joints and pin the smoother

A dragged point is stored against the joint index as displayed (after any
L/R swap), with confidence 1.0. Smoothing is a view-layer transform applied to
the corrected trajectories, and corrected points are restored afterwards so
what you placed stays where you put it. "Interpolate between" fills a joint
linearly between two frames using their current (typically corrected)
positions and marks the results as interpolated corrections, so one undo
removes them all. Undo/redo covers events and corrections (200 steps).

## Event detection

Takeoff and landing come from the vertical position of the **lowest** foot
(while running one foot is always down, so only a real flight lifts it),
gap-filled and Savitzky-Golay smoothed, with hysteresis thresholds expressed
as fractions of the athlete's pixel height in that frame (leave the ground
above 6 %, back on it below 2 %, never below 2.5 times the measured noise).
Confidence combines signal clarity, flight-time plausibility (0.15 to 1.2 s)
and the share of confident ankle samples. All airborne phases are found; the
clearest one is suggested and the note lists the others so you can trim to a
different jump. The brief only asked for takeoff and landing; "deepest load"
(lowest hip in the second before takeoff) and "contact" (highest wrist in
flight) are suggested too with reduced confidence because they were nearly
free and useful. Event names are unique per project: marking "takeoff" again
moves it.

**The ground is modelled, not assumed.** The first version compared the feet
with a global ground level (90th percentile of the signal). On the real
footage, which is filmed from behind, that found nothing: the player sprints
towards the camera during the smash, so the ground under the feet drops 70 px
within the second of the jump and even a rolling median cannot follow it.
Perspective gives a cue that does: as the athlete approaches, their apparent
body height grows in proportion to how far down the image their feet touch
the floor. The detector now fits ``ground = a + b * body_height`` robustly
(airborne frames are excluded iteratively, ``b`` is never negative), adds a
centred rolling median of the residual for any slow drift the size model
misses, and measures flight against that. Side-on, body height barely varies
and the model degrades gracefully to a rolling median of the foot position.
On the screen recording this puts takeoff at frame 211 and landing at 224
against roughly 207 and 228 by eye; the synthetic clip stays within one frame
of its ground truth.

## Real footage

Clips of the user's own arrived after the first build. They live in
`benchmarks/` with the rest of the real footage, described one entry each in
`benchmarks/clips.json`; `demo/` keeps only the synthetic clip, which is
regenerated rather than stored:

* `20260611_220344.mp4`: a 2 minute 1080p phone recording (HEVC, 30 fps
  despite the container's nominal 120) of jump smashes in a hall, filmed from
  behind-diagonal with other players in frame. The near player is the largest
  detection, so "Track largest person" works; the clip is a long-clip stress
  test (about 3800 frames) and contains several jumps, which is why the
  detector reports every airborne phase.
* `Screen_Recording_20260412_123956_OneDrive.mp4`: a 12 s screen recording
  of a doubles match played back in OneDrive, 2340x1080 with letterbox bars
  and phone UI chrome in the first second, variable frame rate averaging
  37 fps. Filmed from behind at 30 fps: exactly the "imperfect" case the brief
  describes. `tests/test_real_footage.py` runs the full pipeline on its jump
  smash (frames 150 to 300) and is skipped when the file is absent.

From-behind footage tracks well (no lost frames, confidence 0.7 to 0.9) but
the angles are indicative only, and left/right are frequently mirrored; the
"swap L/R" toggle and the camera-side setting exist for this. The README's
filming guidelines still ask for side-on footage for real measurements.

Results on the 2 minute phone clip, processed whole: 3798 frames tracked,
13 lost, identity kept on the near player throughout, and nine airborne
phases reported. The two strongest (at 65 s and 90 s) were checked frame by
frame and are jump smashes; feet rise only 8 to 9 % of body height because
the legs scissor during a smash and the detector deliberately follows the
lowest foot. Two more sanity rules came out of this clip: a candidate whose
feet rise more than 60 % of body height is impossible and is dropped, and so
is one where the athlete's apparent size falls below half its typical value
(the player walking out of frame past the camera produced a "flight" of
128 % of body height). Tracking cost about 350 ms per frame while three other
model runs shared the CPU, and about 200 ms per frame alone.

Cached pose results carry a cache version. The first reader bug (seeking
50 frames late on the VFR clip) left caches that labelled the wrong frames;
bumping `CACHE_VERSION` in `pipeline.py` makes any such result unreachable
rather than trusting a cache written by older code.

Frame rate for both clips is taken from the container's average rate
(OpenCV's `CAP_PROP_FPS`), cross-checked against frame timestamps: the
phone clip really is 30 fps and the screen recording is variable, which is
why time is derived from frame index times the measured average rate.

## Movement profiles and "ideals"

Generalising from the jump smash to lunges, split steps and recovery was
done as a data layer rather than new code paths: a profile lists its events,
its metrics and a reference band per metric (`src/mikiri/movements.py`),
the event buttons and the automatic suggestions follow the selected profile,
and an assessment compares the clip with the bands (UI panel, `summary.md`,
`assessment.json`). Metrics are defined once and shared; profiles pick them
with their own bands, so the scissor-kick profile is the jump smash plus a
"non-racket foot lands first" check, and the block jump adds stance width and
knee symmetry at takeoff.

The bands are labelled coaching heuristics on purpose. Published badminton
biomechanics is thin, mostly elite and male, and a 2D side-on camera cannot
reproduce lab numbers, so the defaults are conservative common-sense ranges
(deepest knee 90 to 135 degrees in the load, contact within -15 to +20 % of
the flight around the apex, lead knee 90 to 125 degrees in a lunge, and so
on) and every band is editable in `movements.json` in the app home; the file
is written with the defaults the first time an assessment runs. Metrics that
depend on size are expressed as percent of body height so they survive
camera distance; racket side and lunge lead leg come from project options
(lead leg "auto" = the more flexed knee at the plant).

Detectors: jumps keep the flight detector; the split step reuses it with
hop-sized thresholds (2 % of body height to enter, 1 % to exit, flights of
0.06 to 0.35 s), which is close to the keypoint noise floor at 30 fps and
says so in its note;
the lunge uses leg compression (vertical hip-to-lowest-foot distance) with
"plant" at its minimum and "recovered" when it returns to 90 % of standing.
"Split-step timing" needs an "opponent contact" event marked by hand, since
the opponent is usually not tracked.

## Court calibration and footwork (roadmap phase 1)

Footwork needs metres, not pixels, so the first generalisation step is a
floor homography: the user clicks four court points with known coordinates
(presets for the doubles/singles corners, the near half, and the near
baseline plus short-service line, because the far court is often out of
frame on phone footage) and `cv2.findHomography` maps the floor plane to a
BWF court frame. Only floor points map correctly, which is why the player's
position is the ankle mid-point and frames between takeoff and landing are
interpolated instead of measured. Positions are smoothed over 0.2 s and
speed is capped at 12 m/s to keep a mis-tracked ankle from producing a
sprint. The court map is drawn twice on purpose: in JavaScript for the live
view (synced with the scrubber) and in OpenCV for `court.png` in the pack.
Zone times use the near half's rear/mid/front bands (2.5 m, short-service
line) and the far half as one zone, since a single tracked player rarely
crosses the net. The homography is stored in the project as clicked points,
not as a matrix, so it survives edits and stays inspectable.

## Racket from the pose first, detector later (roadmap phase 2)

There is no racket keypoint, so the racket head is estimated one racket
length beyond the wrist along the forearm (length from the scale calibration,
else 0.39 of stature). That is honest about what it is: right at contact with
a neutral grip, wrong by the wrist angle in the backswing, and a lower bound
on head speed at 30 fps because pronation and wrist action are invisible to a
2D forearm line. The metrics built on it (contact point above the head,
racket direction after contact, head speed at and around contact) are
therefore either loosely banded or marked informational, and speeds are
given in body heights per second so they need no calibration.

A detector was tried before deciding this: the official COCO YOLOX-s ONNX
runs through rtmlib's detector wrapper unchanged (it returns class ids in
multi-class mode) at about 30 ms per frame. On the three real clips it found
every player, the racket in roughly a third of the frames where it is
visible, and the shuttle never. A one-in-three racket detection would add
jitter rather than accuracy, so the detector is not shipped; the racket
series accepts per-frame detections so a badminton-specific model can slot
in later, and the same experiment settles that shuttle tracking cannot rely
on COCO classes.

## Export videos repeat frames for slow motion

Slow motion is done by writing every frame `slowmo` times at the source frame
rate (capped at 60 fps) rather than lowering the frame rate, because some
phone players stutter below about 10 fps. `summary.md` states the resulting
playback speed. Videos are H.264 `yuv420p` with even dimensions and
`+faststart`. The pack also contains `project.mikiri.json` so it can be
reopened, and the zip is optional but on by default; videos are optional via
the checkbox so the pack stays small enough to upload.

## Scale calibration from height subtracts 7.5 cm

Head-top-to-ankle in pixels is compared with stature minus 7.5 cm (the ankle
keypoint sits above the floor). The two-point method needs no assumption.
Jump height is reported two ways: hip rise from takeoff to peak (needs
calibration for cm) and `g t^2 / 8` from flight time (needs no calibration but
assumes equal takeoff and landing height).

## Web app choices

FastAPI + vanilla JavaScript, no front-end framework or CDN so it works fully
offline and Playwright can test it headlessly. Plots are drawn on canvases by
hand. File picking offers three routes because browsers cannot give the server
a path: a built-in folder browser, a native tkinter dialog (works on Windows,
degrades gracefully elsewhere) and drag-free upload into the app's uploads
folder. Long jobs run in daemon threads with progress polling and a cancel
flag checked every frame.

## Nice-to-haves delivered

All four: side-by-side comparison with event-aligned scrubbers (the second
project's series are overlaid dashed on the plots), scale calibration by
height or two points, segment angles, and `mikiri batch FOLDER` for CLI
processing (tracks the largest person, accepts the automatic events, exports a
pack and saves a project per clip).

## The camera is recovered from the net posts, and error is propagated

Four court corners give a floor homography and nothing else: they cannot say
how high anything is, and they silently misplace anything that is not on the
floor. An ankle keypoint sits 7.5 cm up, which the homography pushes away from
the camera by `z * d / (h - z)` -- 92 cm at the far baseline from a 1.6 m
tripod, systematic rather than random, so it never averages out. Two more
clicks fix it: the net posts are 1.55 m verticals standing at court points
already known, so their tops pin down the camera's height and position. That
also buys jump clearance and stroke contact height in metres.

It fails in one specific way, and the app says so rather than blaming the
clicks: a vertical's top crosses the ground plane's horizon exactly when its
height equals the camera's, so posts filmed from about 1.55 m map arbitrarily
far up the court. `MAX_OFFPLANE_REACH_M` catches that and the message names the
cause. The court calibration survives a failed recovery.

Accuracy is propagated rather than asserted. Keypoint and click covariance go
through the homography's Jacobian into a per-frame ellipse, drawn at 95%
(`NSIGMA_95 = 2.4477` for two dimensions -- a 1-sigma ellipse covers 39%, not
68%, which was a bug once). The heat map is blurred by that same covariance, so
the far court is drawn as the smear it is. Path-length uncertainty divides by
the smoothing window rather than treating every frame as independent, which had
inflated it by the frame rate.

## Tracking is restricted to the court

On real match footage the tracker lost the player after eight seconds and spent
the remaining thirty locked onto a seated line judge: large, still, and just
off the court. Detections are now rejected unless their *feet* fall inside the
calibrated court polygon (with a margin). On that clip it took the player from
24% to 100% of frames on his own half. The polygon is part of the run request
and therefore part of the pipeline cache key.

## Strokes are described; shots are only named on evidence

Smash, clear and drop share nearly identical overhead kinematics and separate
on racket-face angle and what the shuttle does afterwards, neither of which a
single 30 fps camera sees from the body alone. So a contact always gets a
descriptor it can defend -- contact height, forehand or backhand, court zone --
and a *name* only when the shuttle search recovers a launch after that contact.

Naming needs one more thing, found by adversarial review: the launch is
measured in the image, and from behind the baseline -- the recommended footwork
set-up -- a smash foreshortens until it reads as a drop. Every band was reading
an image-plane angle as if it were the world launch. Naming is now gated on
`view_class` and refuses unless the camera is side-on.

## The shuttle is found by brightness, not only by motion

The search used to convert every frame to grayscale on its first line, so
nothing downstream could use the one thing everybody knows about a shuttlecock:
it is bright, and almost nothing else on a court is. Detection was therefore
motion alone, and on the Momota v Lin Dan broadcast motion alone put a launch
on a shoe, a thigh, a hip and the back of a head for 33 of 36 contacts.

Detection is now conjoined with the rise in the **brightest colour channel**,
above the background plate and above the previous frame at once -- "something
bright arrived here". Both terms are signed rises rather than absolute
differences, which is also what kills the trailing ghost: where the shuttle was
is brighter than the room but darker than it was.

Three choices inside that are not obvious:

* **The brightest channel, not the dimmest.** The dimmest means "white" and is
  the sharper filter on feathers, but a yellow plastic shuttle has a blue
  channel as low as the floor's and would vanish. Across five clips the
  brightest channel filters no worse anyway.
* **The gate removes competition, not evidence.** Against nineteen hand-checked
  positions, plain motion finds the shuttle on all of them too. The problem was
  ranking: motion leaves about forty shuttle-sized blobs a frame with the
  shuttle as low as 37th, and only twelve are kept. The gate cuts the field to
  ten and the worst rank to 11.
* **A gate that removed nothing has proved nothing**, so `rise_selectivity`
  measures how much it removed on the footage at hand and every `Launch`
  carries the number and says so in its note when it is near 1.

The players are also cut out of the searched region, which their boxes were
never used for -- they bounded blob size only, and every false launch sat inside
one. The old reason for leaving them in is real and is preserved as an
exemption: the shuttle at contact is at the racket, so a disc around a *known*
racket head stays searchable, and only the post-hit search gets it.

**And a launch has to leave.** The exemption above was itself the next defect,
found by re-running the broadcast and cropping every detection rather than
counting them: on a low contact the racket is beside the foot, so the disc
handed back the brightest, fastest, most shuttle-sized thing on the player. Six
of fourteen launches were still a shoe, a sock or a face, with confidence risen
to 0.88. The separation was exact -- all six had every detection inside a player
box, all eight real ones had every detection outside and the nearest was 118 px
clear -- so most of a launch's detections must now be clear of the players. That
is a definition rather than a threshold: a thing that never leaves the hitter is
not a flight. It takes the pass to 8 of 38 contacts with all eight on the
shuttle. It does not say how often a findable shuttle was missed; recall would
need the flights hand-labelled, not just the positions.

See [docs/shuttle.md](docs/shuttle.md); the ground truth is `shuttle_truth` in
`benchmarks/clips.json`.

## A turn in the shuttle's path is a question, not a contact

A contact *is* the shuttle changing direction, so the turns in a rally-long
track looked like contacts measured directly, on the other object, instead of
inferred from a wrist. They are not, and the reason is the camera: from behind
the baseline the top of a lift reverses the shuttle's image direction as
sharply as a racket does. The seam that settled it, cropped and looked at, is
the shuttle hanging above the court while the player winds up to smash it.
Nothing separated the cases -- not the speed through the seam, not the distance
to a tracked player, not the span against the reachable distance.

The old rule would have withheld the turns. The amended one asks instead, and
this is the clearest case for it: the person who filmed the clip can settle in
a second what no measurement here can. So `turning_seams` reports the turns as
questions, each raised with the shuttle drawn on the video, and the user says
which side hit or that nothing did.

Three choices inside that are worth keeping. **The question does not mention
the pose detector's opinion**, because on this footage that is the thing under
test -- 693 contacts for 29 points -- and showing it would collect agreement
rather than evidence; for the same reason the queue could not be built from
the chain's own contradictions here, which is what every other question in it
is. **Both answers are stored**, as a `SeamVerdict`, and the "not a hit" half
is the point: without it a turn nobody marked cannot be told from a turn nobody
examined, and a count of hits found is not a rate. It is the first record in
this project that says where a contact is *not*. **And the panel refuses a
detection rate**, because the turns are the ones the track *found*, and a hit
the track never saw leaves no turn to judge -- the same gap as "13 of 38 is not
13 out of 38 possible" above, and it needs the flights labelled to close.

## Bouts before any per-rally figure

A clip is not a rally, and dividing a whole-clip total by nothing produced a
"96 m per rally" coaching cue, roughly ten times any published value. The clip
is now cut into bouts of work (speed above a walking pace, or a detected
contact), short gaps closed before short bouts are dropped, and the in-play
aggregates are computed from those. Work density and effective playing time are
withheld when the clip was already trimmed to its rallies, where they would
measure the editing. See [docs/rally.md](docs/rally.md).

## Split steps: presence, not timing, and honestly labelled

The literature's metric is timing against the opponent's contact, which needs
an opponent this app may not be tracking and whose detection error would bias
every timing the same way. What is self-contained is presence against the
player's *own* moves, plus split-to-first-step latency.

Two rewrites were needed for that to mean anything on court footage. Raw ankle
height is dominated by perspective -- crossing the court moves the feet through
a large fraction of a body height without leaving the floor -- so the signal is
detrended by a running median and divided by the per-frame body height. And a
move is a prominent speed *peak*, not a run of fast frames: an elite player is
above any walking threshold almost continuously, and run-based detection found
three moves in a forty-second rally where peak-based finds thirty-five.

The detector is not validated against labelled footage and says so in its own
docstring: a brief two-footed rise before a move is a split step, but so is a
recovery push-off. The rate is a lower bound on preparation of some kind.

## A cut between points is a bout boundary, and a splice is not a scene change

The cut detector asked for half the picture to change, which a cut to a
replay or the crowd does and a cut between two points on a locked-off camera
never does: measured on the men's doubles clip the fifteen point cuts change
4% to 15% of the pixels against a median of 1.6%. What marks them is that
the change is one frame, five to thirty times the frames around it, where a
smash with four players moving changes as much for a third of a second and
never stands far above its own neighbourhood. `find_splices` uses both the
floor and the ratio, and the rule was checked against every clip in the
benchmarks before it was kept.

Two things a splice deliberately does not do. It does not split the clip into
shots for thresholding, because both sides of it are the same scene with the
same motion distribution, and thresholding each point on its own would put
the threshold inside the point. And it does not count toward `MANY_CUTS`,
the rule that refuses to split an uncalibrated directed clip: the twelve
minutes of Lin Dan have 56 splices and split correctly by motion, because
the walk-backs are still in them. A splice starts a new segment and ends a
bout, and that is all.

## Partners are told apart by appearance where they can be, and flagged where they cannot

Continuity alone was the doubles tracker's identity within a side, and the
first real clip measured it: over one game the two near trackers swapped
people sixteen times, ten at crossings and six at the cuts between points,
read off the two players' shoes, which differ where their shirts do not.
Appearance is now consulted whenever an overlap ends and on the first frame
after a cut, as a per-part colour signature -- torso, thighs, shins, feet --
because a whole-box histogram buries the one part that differed under the
shirt that did not.

The rule that keeps this honest is the separability gate. The two partners'
references are compared only when they differ by more than either varies on
its own frame to frame (`SEPARABLE_RATIO`); below that the crossing is
marked `unresolved` on both trackers and the continuity stands unchecked,
and the Formation panel says how many crossings were settled and how many
were not. Two players in matching kit and matching shoes, as the far pair on
that clip, are the case a colour signature cannot help with, and guessing
between them on noise would put one player's shots in the other's record --
the same class of mistake as reporting a number the measurement cannot
defend. The review queue is where an unresolved crossing goes next.

## The court is proposed from its lines, by a vote, and the user decides

The court had to be clicked before anything tactical could run, and on the
doubles clip it could not be clicked at all. `courtfind.py` fits the court
model to the painted lines instead (`docs/court-detection.md`).

The decision that matters is what to believe. On single frames the right
court's line share ran from 0.50 to 0.91 and wrong courts covering the
picture reached 0.66: a court laid one line off its place still finds paint
under most of its own lines, so the ranges overlap and no threshold on one
frame is defensible. What separates them is that the right court is the same
in every frame and the wrong ones depend on where the players stood. So
twenty frames vote, a court needs three of them and twice the votes of its
nearest rival, and it is refitted on the median of the frames that agreed.
On the five benchmark clips with a court in view that proposed the right one
every time, 1.4 to 7.9 px from the fitted calibrations, and it refused the
three without.

A vote cannot catch a wrong court that every frame agrees on. Nothing
measured did that and nothing proves it cannot, which is the case the
tactical module's amendment exists for: there is somebody to ask. The result
is drawn over the video and stored only when accepted, and a calibration
that came this way says so (`CourtCalibration.source`), because a click is a
few pixels off and a detection is either on the lines or a whole line out,
and whoever reads a surprising position later needs to know which to
suspect.

Two things were tried and are not in the code. A second score, the share of
paint inside the court that the model explains, rated the wrong fits above
the right ones on the doubles clip. And a floor-colour filter that kept one
floor chose the advertising boards on the broadcast; the search now runs
once per floor and lets the pixels rank the results.

It is not run unasked. Feeding the proposal to the segmenter would close the
uncalibrated-broadcast gap, but a wrong court there excludes real play, and
that has not been measured.

## Coaching says at most three things, with the evidence attached

Advice is capped at three cues because a list of twelve is a list of none.
Every cue carries the value, the band it missed, where that band comes from
(published figure or stated heuristic), and a confidence that includes the
measurement uncertainty. A data-quality cue fires when the measurement itself
is not good enough to conclude from, and it is never dropped in favour of a
technical one. Bands are user-editable in `coaching.json`.

## Things deliberately not done

* No GPU paths: ONNX Runtime CPU only, as requested.
* No telemetry, analytics or update checks.
* No full 3D reconstruction and no intrinsic calibration. The camera's height
  and position are recovered on the court plane from the net posts, which is
  what the floor measurements need; everything off that plane is still a
  single-camera 2D estimate, and the UI and `summary.md` say so plainly.
