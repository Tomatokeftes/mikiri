"""Finding the court from its painted lines, on courts drawn where the answer is known."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from mikiri import courtfind
from mikiri.court import COURT_LENGTH, DOUBLES_WIDTH, compute_homography, court_to_image

WIDTH, HEIGHT = 1280, 720
FLOOR = (90, 150, 60)
SURROUND = (120, 70, 40)


def _camera(near_y: float = 660.0, far_y: float = 300.0) -> np.ndarray:
    """Court-to-image homography of a camera raised behind the near baseline.

    Built from where the four doubles corners land, so a test can say where
    the near baseline is in the picture, including below its bottom edge.
    """
    image = [[200.0, near_y], [1080.0, near_y], [860.0, far_y], [420.0, far_y]]
    H, _ = compute_homography(image, courtfind.CORNERS)
    return np.linalg.inv(H)


def _draw(H: np.ndarray, blobs: list[tuple[int, int]] | None = None, seed: int = 0) -> np.ndarray:
    """A frame of a court seen through ``H``: a mat, its lines, a surround, and people.

    The lines are drawn a few pixels wide and the picture blurred, so the
    detector meets ridges and not one-pixel ideal lines; ``blobs`` are dark
    shapes standing on the court, hiding whatever paint is under them.
    """
    rng = np.random.default_rng(seed)
    frame = np.full((HEIGHT, WIDTH, 3), SURROUND, np.uint8)
    mat = courtfind._project(
        H,
        np.array(
            [
                [-1.0, -1.5],
                [DOUBLES_WIDTH + 1.0, -1.5],
                [DOUBLES_WIDTH + 1.0, COURT_LENGTH + 1.5],
                [-1.0, COURT_LENGTH + 1.5],
            ]
        ),
    )
    cv2.fillPoly(frame, [np.rint(mat).astype(np.int32)], FLOOR)
    for a, b in courtfind.model_segments():
        pts = courtfind._project(H, np.stack([a, b]))
        cv2.line(
            frame,
            tuple(int(v) for v in np.rint(pts[0])),
            tuple(int(v) for v in np.rint(pts[1])),
            (240, 240, 240),
            3,
            cv2.LINE_AA,
        )
    for x, y in blobs or []:
        cv2.ellipse(frame, (x, y - 60), (22, 70), 0, 0, 360, (30, 30, 40), -1)
    frame = cv2.GaussianBlur(frame, (3, 3), 0)
    noise = rng.normal(0, 3, frame.shape)
    return np.clip(frame.astype(float) + noise, 0, 255).astype(np.uint8)


def _crowd(seed: int = 0) -> np.ndarray:
    """A frame with texture and no court in it: what a close-up or the stands look like."""
    rng = np.random.default_rng(seed)
    small = rng.integers(20, 220, (HEIGHT // 8, WIDTH // 8, 3), dtype=np.uint8)
    return cv2.resize(small, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)


def _reader(frames: list[np.ndarray]):
    return lambda idx: frames[idx] if 0 <= idx < len(frames) else None


def test_a_court_drawn_in_a_frame_is_found_where_it_was_drawn():
    """The search has to return the court, not a court.

    The first prototype scored every hypothesis against the ridge mask alone
    and its best answer on every real frame was a court folded flat onto the
    net tape. The distance asserted here is over the lines in the picture.
    """
    H = _camera()
    best = courtfind.detect_court(_draw(H)).best
    assert best is not None
    assert courtfind.court_distance(best.court_to_image, H, (HEIGHT, WIDTH)) < 2.0
    assert best.line_share > 0.8
    assert best.coverage == pytest.approx(1.0)


def test_the_near_end_is_the_lower_one_and_its_left_is_on_the_left():
    """The court is its own mirror image, so the fit alone cannot say which end is near.

    The court frame defines ``y = 0`` as the end nearer the camera
    (``mikiri.court``); a detection that returned the far baseline as the
    near one would put every player at the wrong end.
    """
    best = courtfind.detect_court(_draw(_camera())).best
    corners = courtfind._project(best.court_to_image, courtfind.CORNERS)
    near_left, near_right, far_right, far_left = corners
    assert near_left[1] > far_left[1] and near_right[1] > far_right[1]
    assert near_left[0] < near_right[0] and far_left[0] < far_right[0]


def test_a_court_whose_near_baseline_is_below_the_picture_is_still_found():
    """The doubles benchmark clip cannot be calibrated by clicking for exactly this reason.

    Its near corners are under the bottom edge, and every preset starts from
    them. The detector fits the lines that are in the picture and
    extrapolates the rest.
    """
    H = _camera(near_y=800.0)
    best = courtfind.detect_court(_draw(H)).best
    assert best is not None
    assert courtfind.court_distance(best.court_to_image, H, (HEIGHT, WIDTH)) < 3.0
    assert best.coverage < 1.0


def test_people_standing_on_the_lines_do_not_move_the_court():
    """A player hides a handful of line samples and must not change the answer."""
    H = _camera()
    blobs = [(520, 560), (760, 420), (640, 640)]
    best = courtfind.detect_court(_draw(H, blobs)).best
    assert best is not None
    assert courtfind.court_distance(best.court_to_image, H, (HEIGHT, WIDTH)) < 3.0


def test_frames_that_agree_become_a_proposal_with_painted_points_inside_the_frame():
    """What comes back has to be a calibration the rest of the app can store and draw.

    Four points on painted intersections inside the frame, in the presets'
    order, which reproduce the court when the homography is rebuilt from
    them the way ``set_court`` rebuilds it.
    """
    H = _camera(near_y=800.0)
    frames = [_draw(H, [(400 + 60 * k, 500)], seed=k) for k in range(6)]
    proposal = courtfind.find_court(_reader(frames), range(6))
    assert proposal.found, proposal.reason
    assert proposal.agreeing == 6 and proposal.rival == 0
    points = np.array(proposal.image_points)
    assert points.shape == (4, 2)
    assert (points[:, 0] >= 0).all() and (points[:, 0] < WIDTH).all()
    assert (points[:, 1] >= 0).all() and (points[:, 1] < HEIGHT).all()
    rebuilt, _ = compute_homography(proposal.image_points, proposal.court_points)
    samples, _ = courtfind.model_samples(1.0)
    drift = court_to_image(rebuilt, samples) - courtfind._project(H, samples)
    visible = courtfind._in_frame(H, samples, (HEIGHT, WIDTH))
    assert np.abs(drift[visible]).max() < 3.0
    near_left, near_right, far_right, far_left = np.array(proposal.court_points)
    assert near_left[1] == near_right[1] < far_left[1] == far_right[1]
    assert near_left[0] == far_left[0] < near_right[0] == far_right[0]


def test_a_clip_with_no_court_in_it_gets_no_proposal_and_a_reason():
    """Refusing has to be the answer on footage with nothing to find.

    A broadcast's close-ups and crowd shots are most of some clips; a
    proposal from them would be a calibration of the stands.
    """
    frames = [_crowd(seed=k) for k in range(5)]
    proposal = courtfind.find_court(_reader(frames), range(5))
    assert not proposal.found
    assert proposal.reason
    assert proposal.image_points == []


def test_frames_that_find_two_different_courts_are_refused_not_averaged():
    """One frame's best court is not to be believed, which is why the frames vote.

    On real footage a court laid one line off its place scored within a few
    hundredths of the true one, and what told them apart was that the true
    one was the same in every frame. So when the frames split evenly between
    two courts there is nothing to tell them apart with, and the answer is
    to say so.
    """
    a = _camera()
    b = _camera(near_y=600.0, far_y=260.0)
    frames = [_draw(a, seed=k) for k in range(3)] + [_draw(b, seed=k) for k in range(3)]
    proposal = courtfind.find_court(_reader(frames), range(6))
    assert not proposal.found
    assert proposal.agreeing == 3 and proposal.rival == 3
    assert "disagree" in proposal.reason


def test_one_stray_frame_does_not_stop_the_court_the_rest_agree_on():
    """A replay from another camera is a second court in a few frames, and is outvoted."""
    a = _camera()
    b = _camera(near_y=600.0, far_y=260.0)
    frames = [_draw(a, seed=k) for k in range(5)] + [_draw(b)]
    proposal = courtfind.find_court(_reader(frames), range(6))
    assert proposal.found, proposal.reason
    assert proposal.agreeing == 5 and proposal.rival == 1
    assert courtfind.court_distance(proposal.court_to_image, a, (HEIGHT, WIDTH)) < 2.0


def test_too_few_frames_agreeing_is_not_a_proposal():
    """Two frames can agree on a wrong court by sharing the same hidden line."""
    H = _camera()
    frames = [_draw(H), _draw(H, seed=1), _crowd(), _crowd(1), _crowd(2)]
    proposal = courtfind.find_court(_reader(frames), range(5))
    assert not proposal.found
    assert proposal.agreeing == 2
    assert str(courtfind.MIN_AGREEING) in proposal.reason


def test_the_search_stops_when_it_is_cancelled():
    """A cancel must not wait for twenty frames at a second or two each."""

    from mikiri.jobs import JobCancelledError

    calls = []

    def cancel() -> None:
        calls.append(1)
        if len(calls) > 2:
            raise JobCancelledError

    frames = [_draw(_camera(), seed=k) for k in range(6)]
    with pytest.raises(JobCancelledError):
        courtfind.find_court(_reader(frames), range(6), check_cancel=cancel)
    assert len(calls) == 3


def test_sampled_frames_are_spread_across_the_range_and_stay_inside_it():
    """The vote is only independent if the frames are from different moments."""
    frames = courtfind.sample_frames(100, 1100, 20)
    assert len(frames) == 20
    assert frames[0] >= 100 and frames[-1] < 1100
    assert min(np.diff(frames)) >= 40
    assert courtfind.sample_frames(5, 8, 20) == [5, 6, 7]
    assert courtfind.sample_frames(10, 10) == []


def test_two_fits_of_one_court_are_compared_on_the_lines_in_the_picture():
    """Comparing courts by their corners calls two good fits different courts.

    From eye level the far corners project near the horizon, where a pixel
    of disagreement on the visible lines is hundreds on the corners; the
    doubles corners of two right answers on the eye-level benchmark clip sat
    that far apart while their lines agreed to two pixels.
    """
    H = _camera()
    nudge = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, -0.5], [0.0, 0.0, 1.0]])
    assert courtfind.court_distance(H, nudge @ H, (HEIGHT, WIDTH)) < 1.0
    shifted = H @ np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.76], [0.0, 0.0, 1.0]])
    assert courtfind.court_distance(H, shifted, (HEIGHT, WIDTH)) > courtfind.SAME_COURT * HEIGHT


def test_an_accepted_proposal_is_stored_as_detected_and_a_click_is_not(tracked_session):
    """Where a calibration came from is provenance, and dropping it hides which failure to suspect.

    A clicked court is off by a few pixels; a detected one is on the lines
    or a whole line out. The record has to say which this is, and a clicked
    calibration must not carry detection figures that were never measured.
    """
    image = [[100.0, 900.0], [900.0, 900.0], [700.0, 300.0], [300.0, 300.0]]
    court = [[0.46, 0.76], [5.64, 0.76], [5.64, 12.64], [0.46, 12.64]]
    figures = {"sampled": 20, "agreeing": 14, "rival": 2, "line_share": 0.83}
    cal = tracked_session.set_court("detected", image, court, 3, None, "detected", figures)
    assert cal.source == "detected"
    assert cal.detection == figures
    assert tracked_session.state()["court"]["source"] == "detected"
    cal = tracked_session.set_court("doubles_corners", image, None, 3, None, "clicked", figures)
    assert cal.source == "clicked"
    assert cal.detection is None


def test_looking_for_the_court_stores_nothing(tracked_session):
    """The search returns a proposal; only the user's acceptance makes it the calibration.

    The demo clip has no court in it, so this also pins the refusal through
    the session: a reason, no points, and the project's court untouched.
    """
    tracked_session.clear_court()
    result = tracked_session.find_court()
    assert result["found"] is False
    assert result["reason"]
    assert tracked_session.project.court is None


# -- the benchmark clips -------------------------------------------------------
#
# Slow because each reads frames from across a real clip. Ten frames a clip
# and not the app's twenty, which halves the time and still leaves the vote
# with a clear majority on every clip here.

REAL_FRAMES = 10


def _manifest_court(clip_id: str) -> np.ndarray:
    from mikiri.benchmarks import clip

    court = clip(clip_id)["court"]
    H, _ = compute_homography(court["image_points"], court["world_points"])
    return np.linalg.inv(H)


def _find_on_clip(clip_id: str, start: int, end: int):
    from mikiri.benchmarks import clip_path
    from mikiri.video import VideoReader

    path = clip_path(clip_id)
    if path is None:
        pytest.skip(f"benchmark clip {clip_id!r} not present")
    with VideoReader(path) as reader:
        frames = courtfind.sample_frames(start, end, REAL_FRAMES)
        proposal = courtfind.find_court(reader.read, frames)
        shape = reader.read(frames[0]).shape[:2]
    return proposal, shape


@pytest.mark.slow
def test_the_eye_level_broadcast_court_is_found_with_its_far_half_hidden():
    """The hardest view here: the far half of the court is a strip behind the net.

    Only the near half's lines can be seen, which is where a court laid one
    line off scored within a few hundredths of the true one on single frames
    (0.59 to 0.65 against 0.66 to 0.72). The vote has to pick the true one:
    measured 2.1 px from the manifest's fitted calibration with 18 of 20
    frames agreeing.
    """
    proposal, shape = _find_on_clip("lindan_rally", 0, 1199)
    assert proposal.found, proposal.reason
    assert proposal.agreeing >= 2 * max(proposal.rival, 1)
    truth = _manifest_court("lindan_rally")
    assert courtfind.court_distance(proposal.court_to_image, truth, shape) < 8.0


@pytest.mark.slow
def test_a_broadcast_with_cutaways_votes_only_with_its_court_frames():
    """Most of a broadcast is not the main camera, and those frames must not vote.

    Game one of the Momota broadcast is 60% close-ups, replays, crowd and
    adverts. Measured: 14 of 20 frames voted, 13 for the same court, 1.4 px
    from the calibration that was fitted to the lines by hand.
    """
    from mikiri.benchmarks import clip

    lo, hi = clip("momota_lindan_broadcast")["game_one"]["trim"]
    proposal, shape = _find_on_clip("momota_lindan_broadcast", lo, hi)
    assert proposal.found, proposal.reason
    assert proposal.voting < proposal.sampled
    truth = _manifest_court("momota_lindan_broadcast")
    assert courtfind.court_distance(proposal.court_to_image, truth, shape) < 5.0
    assert proposal.line_share > 0.8


@pytest.mark.slow
def test_the_clip_that_cannot_be_clicked_is_calibrated_from_its_lines():
    """The doubles clip's near corners are below the picture, so no preset can be clicked on it.

    Its manifest calibration was fitted by hand from a rough start. The
    proposal lands within the manifest's own looseness of it -- 7.9 px
    measured, on a clip where the manifest finds 0.67 of its lines and the
    proposal 0.84 -- and its four points are inside the frame, which the
    manifest's are not.
    """
    proposal, shape = _find_on_clip("doubles_lee_yoo_fu_zhang", 0, 16469)
    assert proposal.found, proposal.reason
    truth = _manifest_court("doubles_lee_yoo_fu_zhang")
    assert courtfind.court_distance(proposal.court_to_image, truth, shape) < 20.0
    assert proposal.line_share > 0.75
    points = np.array(proposal.image_points)
    assert (points[:, 1] < shape[0]).all() and (points[:, 0] >= 0).all()


@pytest.mark.slow
def test_a_clip_with_no_findable_court_is_refused_on_real_footage():
    """Refusal has to hold on real pixels, not only on generated noise.

    The side-on portrait clip shows a strip of one court's corner. Single
    frames there produced fits with line shares up to 0.80 on a third of a
    court; none covered half a court and no two agreed.
    """
    proposal, _ = _find_on_clip("side_on_smash", 0, 419)
    assert not proposal.found
    assert proposal.reason
    assert proposal.image_points == []
