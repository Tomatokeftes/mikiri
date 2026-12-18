"""Finding the court without being told where it is.

Everything that needs the court -- positions in metres, the other player,
rallies, the test that tells a broadcast's main camera from its close-ups --
has waited on four clicks, and on one benchmark clip the four clicks cannot
be made at all, because the near corners are below the bottom of the picture.
This module proposes the calibration instead, from the painted lines.

One frame, in :func:`detect_court`:

1. **Ridges.** Pixels brighter than their neighbourhood by a line's contrast,
   thinned to one pixel down the middle of each ridge.
2. **Lines.** Hough segments merged into long straight lines, kept only where
   paint actually lies under most of their length.
3. **Floors.** Lines grouped by the colour beside them. A court's lines all
   have the same floor on both sides; the net tape has the crowd behind it
   and an advertising board has its own artwork.
4. **Families.** Within a floor, the two largest sets of lines that share a
   vanishing point: the lines along the court and the lines across it.
5. **Hypotheses.** Two lines of each family bound a quadrilateral, and every
   way that quadrilateral could be two of the court's five lengthwise lines
   and two of its six cross lines is a homography. Each is scored by how much
   of the whole court's paint it finds, less what it predicts and does not
   find.
6. **Refinement and ranking.** The best few are slid until their lines sit on
   the ridges and ranked by the same line score the segmenter already trusts
   (:func:`mikiri.segments.court_visibility`).

**One frame is not enough to believe, and that is measured.** A court's lines
are evenly enough spaced that a copy laid one line off its true place still
finds paint under most of its own. On 24 frames from each benchmark clip the
right court's line share ran from 0.50 (the dim end of ``lindan_source``) to
0.91, and wrong courts that covered the picture reached 0.66 -- the ranges
overlap, so no threshold on a single frame separates them. A measure of how
much of the paint inside the court the model explains was tried as a second
test and removed: it scored the wrong fits *higher* than the right ones on the
doubles clip.

What does separate them is that the right court is the same court in every
frame and the wrong ones depend on where the players stood. So
:func:`find_court` samples frames across the clip, lets each cast one vote,
and proposes a court only when several frames found the same one and no rival
court came close; it then refits on the median of those frames, which has no
players in it.

That still leaves the case no vote can catch, a wrong court that every frame
agrees on, which is why the result is a *proposal*. It is drawn over the
video and the person who filmed it accepts or declines; a calibration that
came from here says so (:attr:`mikiri.court.CourtCalibration.source`).

Not handled, and refused rather than guessed: a court mostly out of the
picture, a moving camera, and halls whose badminton lines share a wooden
floor with three other sports' -- on both such clips here the best fit never
passed 0.6.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import least_squares

from mikiri.court import (
    COURT_LENGTH,
    DOUBLES_WIDTH,
    LONG_SERVICE_FROM_BASELINE,
    NET_Y,
    SHORT_SERVICE_FROM_NET,
    SIDE_ALLEY,
)

#: Where the court's lengthwise lines are, across it: both doubles sidelines,
#: both singles sidelines and the centre line.
MODEL_XS = (0.0, SIDE_ALLEY, DOUBLES_WIDTH / 2, DOUBLES_WIDTH - SIDE_ALLEY, DOUBLES_WIDTH)
#: Where its cross lines are, along it: the baselines, the doubles long
#: service lines and the short service lines. The net has no painted line.
MODEL_YS = (
    0.0,
    LONG_SERVICE_FROM_BASELINE,
    NET_Y - SHORT_SERVICE_FROM_NET,
    NET_Y + SHORT_SERVICE_FROM_NET,
    COURT_LENGTH - LONG_SERVICE_FROM_BASELINE,
    COURT_LENGTH,
)
#: The doubles corners in the order every preset uses: near-left, near-right,
#: far-right, far-left.
CORNERS = np.array(
    [[0.0, 0.0], [DOUBLES_WIDTH, 0.0], [DOUBLES_WIDTH, COURT_LENGTH], [0.0, COURT_LENGTH]]
)

#: Pixel sizes below are for a frame this tall and scale with the frame.
REFERENCE_HEIGHT = 1080
#: Never scale a pixel tolerance below this fraction of itself: at 480p a
#: two-pixel tolerance would round to nothing.
MIN_SCALE = 0.6
#: Side of the tophat that finds ridges. Wider than the widest painted line
#: seen here, a dozen pixels at the near edge of a 1080p hall recording.
TOPHAT_PX = 17
#: Grey levels a ridge must stand above its neighbourhood. A little above
#: :data:`mikiri.segments.LINE_CONTRAST`, because this mask is searched for
#: lines and every false ridge is a false line, where that one only scores.
LINE_RISE = 28
#: Share of a line's length that must have paint under it. The Hough gap
#: bridges a row of heads or a run of lettering into a line; a painted line
#: has no holes except where a player stands on it.
MIN_PAINTED_SHARE = 0.5
#: Lines kept from one frame, longest first. A broadcast frame has two
#: hundred before the floors are told apart.
MAX_LINES = 160
#: How far out the colour beside a line is read, clear of the line itself.
FLANK_PX = 9.0
#: Largest colour difference, in Lab units, between two patches of one floor.
FLOOR_DELTA = 22.0
#: Weight of lightness in that difference. A floor has glare in the middle
#: and shadow at the edges: at 0.35 the lit centre of one court read as a
#: different floor from its own corners.
L_WEIGHT = 0.15
#: Floors searched, the most painted length first. The court was the fourth
#: on one broadcast frame, behind two rows of advertising and the surround.
MAX_FLOORS = 4
#: Fewest lines that make a floor worth searching.
MIN_FLOOR_LINES = 4
#: Angle within which a line counts as pointing at a vanishing point.
VP_TOLERANCE_DEG = 2.5
#: Lines kept per family. Eight each is 784 quadrilaterals and under two
#: seconds; twelve was nine times the work and found nothing more once the
#: floors had been separated.
FAMILY_CAP = 8
#: A projected sample is on a line when it is this close to one.
HIT_TOLERANCE_PX = 2.5
#: What a predicted line with no paint under it costs, against one found.
#: Below one, because players and the net hide paint that is really there.
MISS_WEIGHT = 0.5
#: Least share of the court's lines that must fall inside the picture. A
#: third of a court is enough to draw one on a row of floor seams; this is
#: the search's own bar, and a proposal's is :data:`MIN_COVERAGE`.
MIN_IN_FRAME = 0.3
#: Least share of the frame a court may cover: smaller, and it is a pattern
#: on an advertising board.
MIN_COURT_AREA = 0.04
#: Sample spacing along the lines for the search, and for the final scores.
COARSE_SPACING_M = 0.67
FINE_SPACING_M = 0.25
#: Hypotheses carried out of each floor's search, and refined.
KEEP = 40
REFINE = 10
#: Distance beyond which a sample stops pulling during refinement, so a line
#: hidden behind the net does not drag the rest toward the nearest advert.
RESIDUAL_CAP_PX = 8.0
#: Line share at which a floor's best court ends the search of the others.
SURE_SHARE = 0.6
#: Two courts are the same court when their in-frame lines agree to within
#: this fraction of the frame height. Right answers sat one to three pixels
#: apart frame to frame; the nearest wrong one was thirty-four.
SAME_COURT = 0.015

#: Frames sampled across the clip by :func:`find_court`.
SAMPLE_FRAMES = 20
#: A frame votes when its best court covers at least this much of the model
#: and finds at least this share of its lines. Both are the lowest values a
#: *right* answer took on the benchmark frames, not bars a wrong one cannot
#: clear: the vote is what tells them apart.
MIN_COVERAGE = 0.5
MIN_VOTE_SHARE = 0.5
#: Fewest frames that must have found the same court.
MIN_AGREEING = 3
#: The proposed court needs at least this many times the votes of the next
#: court.
RIVAL_FACTOR = 2.0
#: Frames whose median is refitted, enough for the players to drop out.
MEDIAN_FRAMES = 9
#: Line share the refitted court must reach on that median. The best wrong
#: single-frame fits stopped at 0.66 and most right ones start there, so this
#: is a floor under the vote, not a test that stands on its own.
MIN_PROPOSAL_SHARE = 0.6


@dataclass
class ImageLine:
    """One straight painted line: ``a x + b y + c = 0`` with a unit normal, and its extent."""

    a: float
    b: float
    c: float
    p0: tuple[float, float]
    p1: tuple[float, float]
    #: Pixels of paint under it.
    support: float

    @property
    def hom(self) -> np.ndarray:
        """The line in homogeneous form."""
        return np.array([self.a, self.b, self.c])

    @property
    def mid(self) -> np.ndarray:
        """Midpoint of the painted extent."""
        return (np.array(self.p0) + np.array(self.p1)) / 2

    @property
    def direction(self) -> np.ndarray:
        """Unit vector along the line."""
        return np.array([-self.b, self.a])


@dataclass
class CourtCandidate:
    """One fitted court and what it rests on."""

    #: Homography from court metres to image pixels.
    court_to_image: np.ndarray
    #: Lines found less lines predicted and missing, in samples: the ranking.
    evidence: float = 0.0
    #: Share of the in-frame line samples with paint under them.
    line_share: float = float("nan")
    #: Share of the whole court's lines that fall inside the frame.
    coverage: float = float("nan")


@dataclass
class CourtDetection:
    """What one frame gave: its candidates best first, and the lines they came from."""

    candidates: list[CourtCandidate] = field(default_factory=list)
    lines: list[ImageLine] = field(default_factory=list)

    @property
    def best(self) -> CourtCandidate | None:
        """The top candidate, if any."""
        return self.candidates[0] if self.candidates else None


@dataclass
class CourtProposal:
    """The court a clip's frames agreed on, or why there is none to propose."""

    found: bool
    #: Why nothing is proposed; empty when something is.
    reason: str = ""
    court_to_image: np.ndarray | None = None
    #: Four painted intersections inside the frame and their court metres,
    #: near-left, near-right, far-right, far-left: a calibration in the form
    #: the rest of the app stores.
    image_points: list[list[float]] = field(default_factory=list)
    court_points: list[list[float]] = field(default_factory=list)
    #: A frame that voted for this court, for showing it.
    frame: int | None = None
    sampled: int = 0
    voting: int = 0
    agreeing: int = 0
    rival: int = 0
    line_share: float = float("nan")
    coverage: float = float("nan")

    def outline(self) -> list[list[list[float]]]:
        """The court's painted lines as image segments, for drawing the proposal."""
        if self.court_to_image is None:
            return []
        out = []
        for a, b in model_segments():
            pts = _project(self.court_to_image, np.stack([a, b]))
            if np.isfinite(pts).all():
                out.append([[round(float(x), 1), round(float(y), 1)] for x, y in pts])
        return out

    def to_dict(self) -> dict:
        """JSON view for the API."""

        def number(value: float) -> float | None:
            return round(float(value), 3) if np.isfinite(value) else None

        return {
            "found": self.found,
            "reason": self.reason,
            "image_points": self.image_points,
            "court_points": self.court_points,
            "frame": self.frame,
            "sampled": self.sampled,
            "voting": self.voting,
            "agreeing": self.agreeing,
            "rival": self.rival,
            "line_share": number(self.line_share),
            "coverage": number(self.coverage),
            "outline": self.outline(),
        }


def model_segments() -> list[tuple[np.ndarray, np.ndarray]]:
    """The painted floor lines of a full court, as metre endpoints."""
    from mikiri.segments import _court_lines

    return _court_lines()


def model_samples(spacing_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Points along every painted line, and whether each line runs along the court.

    Returns ``(k, 2)`` court metres and a ``(k,)`` flag, true on the sidelines
    and the centre line, false on the lines that cross the court.
    """
    rows = []
    flags = []
    for a, b in model_segments():
        length = float(np.linalg.norm(b - a))
        count = max(2, int(round(length / spacing_m)) + 1)
        t = np.linspace(0.0, 1.0, count)[:, None]
        rows.append(a + t * (b - a))
        flags.append(np.full(count, abs(b[0] - a[0]) < 1e-9))
    return np.concatenate(rows, axis=0), np.concatenate(flags)


def _scale(height: int) -> float:
    return max(height / REFERENCE_HEIGHT, MIN_SCALE)


def line_mask(frame: np.ndarray) -> np.ndarray:
    """Thin bright ridges, one pixel wide: where a painted line could be."""
    grey = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    k = max(7, int(round(TOPHAT_PX * grey.shape[0] / REFERENCE_HEIGHT)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    top = cv2.morphologyEx(grey, cv2.MORPH_TOPHAT, kernel)
    ridge = (top >= LINE_RISE).astype(np.uint8) * 255
    # One pixel down the middle of each ridge: a line painted near the camera
    # is a dozen pixels wide, and a band that wide holds several straight
    # lines where the court has one. Before this, three of a family's eight
    # places went to the same sideline.
    return cv2.ximgproc.thinning(ridge)


def _fit_line(points: np.ndarray, weights: np.ndarray) -> tuple[float, float, float]:
    """Total least squares line through weighted points, unit normal form."""
    w = weights / weights.sum()
    mean = (points * w[:, None]).sum(axis=0)
    d = points - mean
    cov = (d * w[:, None]).T @ d
    _, vecs = np.linalg.eigh(cov)
    normal = vecs[:, 0]
    return float(normal[0]), float(normal[1]), float(-normal @ mean)


def _dedupe(lines: list[ImageLine], tol: float, gap: float) -> list[ImageLine]:
    """Fold together lines that are the same paint found twice."""
    cos_same = np.cos(np.radians(1.5))
    kept: list[ImageLine] = []
    for ln in sorted(lines, key=lambda item: -item.support):
        ends = np.array([ln.p0, ln.p1])
        for other in kept:
            if abs(float(ln.direction @ other.direction)) < cos_same:
                continue
            if np.abs(ends @ np.array([other.a, other.b]) + other.c).max() > tol:
                continue
            t = ends @ other.direction
            o = np.array([other.p0, other.p1]) @ other.direction
            # Collinear but apart is two lines: the centre line stops at one
            # short service line and starts again at the other.
            if t.max() < o.min() - gap or t.min() > o.max() + gap:
                continue
            lo, hi = min(t.min(), o.min()), max(t.max(), o.max())
            origin = -other.c * np.array([other.a, other.b])
            p0, p1 = origin + lo * other.direction, origin + hi * other.direction
            other.p0, other.p1 = (float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1]))
            break
        else:
            kept.append(ln)
    return kept


def find_lines(mask: np.ndarray) -> list[ImageLine]:
    """Long straight painted lines in a ridge mask, the most paint first."""
    h, w = mask.shape[:2]
    scale = h / REFERENCE_HEIGHT
    segs = cv2.HoughLinesP(
        mask,
        1,
        np.pi / 720,
        threshold=max(20, int(60 * scale)),
        minLineLength=max(25, int(70 * scale)),
        maxLineGap=max(6, int(18 * scale)),
    )
    if segs is None:
        return []
    segs = segs.reshape(-1, 4).astype(float)
    lengths = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    clusters: list[dict] = []
    tol = 3.0 * _scale(h)
    for i in np.argsort(-lengths):
        x0, y0, x1, y1 = segs[i]
        ends = np.array([[x0, y0], [x1, y1]])
        for cl in clusters:
            a, b, c = cl["line"]
            if np.abs(ends @ np.array([a, b]) + c).max() <= tol:
                cl["points"].append(ends)
                cl["weights"].extend([lengths[i], lengths[i]])
                cl["line"] = _fit_line(np.concatenate(cl["points"]), np.array(cl["weights"]))
                break
        else:
            clusters.append(
                {
                    "points": [ends],
                    "weights": [lengths[i], lengths[i]],
                    "line": _fit_line(ends, np.array([1.0, 1.0])),
                }
            )
    lines: list[ImageLine] = []
    fat = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(mask)
    pix = np.stack([xs, ys], axis=1).astype(float)
    for cl in clusters:
        a, b, c = cl["line"]
        direction = np.array([-b, a])
        t = np.concatenate(cl["points"]) @ direction
        lo, hi = t.min(), t.max()
        # Refit on the mask's own pixels inside the extent: segment endpoints
        # are quantised to the Hough grid, the pixels are not.
        d = np.abs(pix @ np.array([a, b]) + c)
        tt = pix @ direction
        near = (d <= tol) & (tt >= lo) & (tt <= hi)
        if near.sum() >= 20:
            a, b, c = _fit_line(pix[near], np.ones(int(near.sum())))
            direction = np.array([-b, a])
            tt = pix[near] @ direction
            lo, hi = tt.min(), tt.max()
        origin = -c * np.array([a, b])
        p0 = origin + lo * direction
        p1 = origin + hi * direction
        along = origin[None, :] + np.arange(lo, hi + 1.0)[:, None] * direction[None, :]
        xi = np.clip(np.rint(along[:, 0]), 0, w - 1).astype(np.intp)
        yi = np.clip(np.rint(along[:, 1]), 0, h - 1).astype(np.intp)
        painted = float(np.count_nonzero(fat[yi, xi]))
        if painted < MIN_PAINTED_SHARE * max(hi - lo, 1.0):
            continue
        lines.append(
            ImageLine(a, b, c, (float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1])), painted)
        )
    lines = _dedupe(lines, tol, 20.0 * scale)
    lines.sort(key=lambda ln: -ln.support)
    return lines[:MAX_LINES]


def _flank_colours(line: ImageLine, lab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median colour just off each side of a line, in Lab."""
    h, w = lab.shape[:2]
    p0, p1 = np.array(line.p0), np.array(line.p1)
    count = max(8, int(float(np.linalg.norm(p1 - p0)) / 4))
    pts = p0 + np.linspace(0.05, 0.95, count)[:, None] * (p1 - p0)
    normal = np.array([line.a, line.b])
    offset = FLANK_PX * _scale(h)
    sides = []
    for sign in (1.0, -1.0):
        q = pts + sign * offset * normal
        xi = np.clip(np.rint(q[:, 0]), 0, w - 1).astype(np.intp)
        yi = np.clip(np.rint(q[:, 1]), 0, h - 1).astype(np.intp)
        sides.append(np.median(lab[yi, xi].astype(float), axis=0))
    return sides[0], sides[1]


def _colour_gap(a: np.ndarray, b: np.ndarray) -> float:
    """Colour difference that forgives lightness."""
    d = a - b
    return float(np.sqrt((L_WEIGHT * d[0]) ** 2 + d[1] ** 2 + d[2] ** 2))


def floor_groups(lines: list[ImageLine], frame: np.ndarray) -> list[list[int]]:
    """Sets of lines painted on the same surface, the most painted length first.

    Only lines with the same colour on both sides belong to a floor. That
    leaves out a court's outermost lines where the mat ends at them, which
    costs nothing: the lines inside are enough to place the court, and the
    final score reads every line off the picture regardless.

    A grey frame has no colours to group by and comes back as one group.
    """
    everything = [list(range(len(lines)))]
    if frame.ndim != 3 or not lines:
        return everything
    lab = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2LAB)
    flanks = [_flank_colours(ln, lab) for ln in lines]

    def beside(ref: np.ndarray) -> list[int]:
        return [
            k
            for k, (a, b) in enumerate(flanks)
            if max(_colour_gap(a, ref), _colour_gap(b, ref)) <= FLOOR_DELTA
        ]

    # Every line whose two sides agree proposes its flank as a floor.
    proposals = [(a + b) / 2 for a, b in flanks if _colour_gap(a, b) <= FLOOR_DELTA]
    groups: list[list[int]] = []
    taken: list[np.ndarray] = []
    for _ in range(MAX_FLOORS):
        best: tuple[float, list[int], np.ndarray | None] = (0.0, [], None)
        for ref in proposals:
            if any(_colour_gap(ref, t) <= FLOOR_DELTA for t in taken):
                continue
            members = beside(ref)
            weight = sum(lines[k].support for k in members)
            if weight > best[0]:
                best = (weight, members, ref)
        if best[2] is None or len(best[1]) < MIN_FLOOR_LINES:
            break
        groups.append(best[1])
        taken.append(best[2])
    return groups or everything


def split_families(lines: list[ImageLine], members: list[int]) -> tuple[list[int], list[int]]:
    """The two largest sets of lines that each share a vanishing point.

    A vanishing point is kept homogeneous, so the cross lines of a court
    seen square-on, which meet at infinity, are a family like any other.
    """
    mids = np.array([lines[k].mid for k in members])
    dirs = np.array([lines[k].direction for k in members])
    homs = np.array([lines[k].hom for k in members])
    support = np.array([lines[k].support for k in members])
    cos_tol = np.cos(np.radians(VP_TOLERANCE_DEG))
    alive = np.ones(len(members), dtype=bool)
    families: list[list[int]] = []
    for _ in range(2):
        best_weight = 0.0
        best_set = np.zeros(len(members), dtype=bool)
        idx = np.nonzero(alive)[0]
        for ii, i in enumerate(idx):
            for j in idx[ii + 1 :]:
                vp = np.cross(homs[i], homs[j])
                norm = np.linalg.norm(vp)
                if norm < 1e-12:
                    continue
                vp = vp / norm
                to_vp = vp[:2][None, :] - mids * vp[2]
                length = np.linalg.norm(to_vp, axis=1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    cos = np.abs((to_vp * dirs).sum(axis=1)) / length
                ok = alive & (length > 1e-9) & (cos >= cos_tol)
                weight = float(support[ok].sum())
                if weight > best_weight:
                    best_weight, best_set = weight, ok
        families.append([members[k] for k in np.nonzero(best_set)[0]])
        alive &= ~best_set
    return families[0], families[1]


def _intersect(l1: ImageLine, l2: ImageLine) -> np.ndarray | None:
    p = np.cross(l1.hom, l2.hom)
    if abs(p[2]) < 1e-9:
        return None
    return p[:2] / p[2]


def _project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    hom = np.concatenate([pts, np.ones((*pts.shape[:-1], 1))], axis=-1) @ H.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return hom[..., :2] / hom[..., 2:3]


def _assignments() -> tuple[np.ndarray, np.ndarray, list[tuple[bool, float, float, float, float]]]:
    """Every way two image line pairs can be two model line pairs.

    Returns the model samples (with the four court corners appended)
    re-expressed in each assignment's unit square, ``(n_assign, k + 4, 2)``;
    which family each sample must land on, ``(n_assign, k)``, true for the
    first; and the assignment list.

    Only one order of each pair is listed. The court is its own mirror image
    both ways, so the other order is the same court relabelled, and
    :func:`normalise_orientation` settles the labels afterwards.
    """
    samples, along = model_samples(COARSE_SPACING_M)
    pts = np.concatenate([samples, CORNERS])
    table = []
    use_first = []
    meta = []
    for swap in (False, True):
        for i, x1 in enumerate(MODEL_XS):
            for x2 in MODEL_XS[i + 1 :]:
                for j, y1 in enumerate(MODEL_YS):
                    for y2 in MODEL_YS[j + 1 :]:
                        u = (pts[:, 0] - x1) / (x2 - x1)
                        v = (pts[:, 1] - y1) / (y2 - y1)
                        table.append(np.stack([v, u] if swap else [u, v], axis=1))
                        use_first.append(along != swap)
                        meta.append((swap, x1, x2, y1, y2))
    return np.asarray(table), np.asarray(use_first), meta


def _unit_to_court(meta: tuple[bool, float, float, float, float]) -> np.ndarray:
    """Homography taking court metres to the assignment's unit square."""
    swap, x1, x2, y1, y2 = meta
    A = np.array(
        [[1 / (x2 - x1), 0, -x1 / (x2 - x1)], [0, 1 / (y2 - y1), -y1 / (y2 - y1)], [0, 0, 1.0]]
    )
    if swap:
        A = np.array([[0, 1.0, 0], [1.0, 0, 0], [0, 0, 1.0]]) @ A
    return A


def _lookup(dist: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per point: is it on a line of this distance map, and is it in the frame."""
    h, w = dist.shape
    finite = np.isfinite(pts).all(axis=-1)
    x = np.where(finite, pts[..., 0], -1.0)
    y = np.where(finite, pts[..., 1], -1.0)
    inside = (x >= 0) & (y >= 0) & (x <= w - 1) & (y <= h - 1)
    xi = np.clip(np.rint(x), 0, w - 1).astype(np.intp)
    yi = np.clip(np.rint(y), 0, h - 1).astype(np.intp)
    hit = inside & (dist[yi, xi] <= HIT_TOLERANCE_PX * _scale(h))
    return hit, inside


def _family_distance(lines: list[ImageLine], members: list[int], shape: tuple) -> np.ndarray:
    """Distance from every pixel to the nearest line of one family, over its painted extent.

    Hypotheses are scored against the lines of the right direction, not
    against the ridge mask: scored against the mask, the best court on every
    frame was one folded flat onto the net tape, every sample on paint.
    """
    canvas = np.full(shape, 255, np.uint8)
    for k in members:
        ln = lines[k]
        cv2.line(
            canvas,
            (int(round(ln.p0[0])), int(round(ln.p0[1]))),
            (int(round(ln.p1[0])), int(round(ln.p1[1]))),
            0,
            1,
        )
    return cv2.distanceTransform(canvas, cv2.DIST_L2, 3)


def _polygon_area(pts: np.ndarray) -> np.ndarray:
    """Shoelace area of ``(..., 4, 2)`` quadrilaterals."""
    x, y = pts[..., 0], pts[..., 1]
    return 0.5 * np.abs((x * np.roll(y, -1, axis=-1) - np.roll(x, -1, axis=-1) * y).sum(axis=-1))


def normalise_orientation(H: np.ndarray) -> np.ndarray:
    """Relabel a court-to-image homography so ``y = 0`` is the near end and ``x = 0`` its left.

    Near is lower in the picture, which is what the court frame means by it
    (:mod:`mikiri.court`). A court filmed exactly side-on has no nearer end
    and gets whichever the fit happened on.
    """
    w, n = DOUBLES_WIDTH, COURT_LENGTH
    flip_y = np.array([[1.0, 0, 0], [0, -1.0, n], [0, 0, 1.0]])
    flip_x = np.array([[-1.0, 0, w], [0, 1.0, 0], [0, 0, 1.0]])
    ends = _project(H, np.array([[w / 2, 0.0], [w / 2, n]]))
    if ends[0, 1] < ends[1, 1]:
        H = H @ flip_y
    sides = _project(H, np.array([[0.0, n / 2], [w, n / 2]]))
    if sides[0, 0] > sides[1, 0]:
        H = H @ flip_x
    return H / H[2, 2]


def _in_frame(H: np.ndarray, pts: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    proj = _project(H, pts)
    return (
        np.isfinite(proj).all(axis=1)
        & (proj[:, 0] >= 0)
        & (proj[:, 1] >= 0)
        & (proj[:, 0] < w)
        & (proj[:, 1] < h)
    )


def refine(H: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Slide a court until its projected lines sit on the ridges of ``mask``.

    The eight parameters are the image positions of four court points chosen
    inside the picture, so each one is a pixel the residual can feel; fitted
    through the doubles corners instead, a court whose far end is over the
    horizon has parameters thousands of pixels off the frame.
    """
    h, w = mask.shape
    samples, _ = model_samples(FINE_SPACING_M)
    vis = samples[_in_frame(H, samples, (h, w))]
    if vis.shape[0] < 8:
        return H
    lo, hi = vis.min(axis=0), vis.max(axis=0)
    if (hi - lo).min() <= 1.0:
        return H
    anchors = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]], float)
    dist = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 3)
    capped = np.minimum(dist, RESIDUAL_CAP_PX).astype(np.float32)

    def build(params: np.ndarray) -> np.ndarray | None:
        try:
            return cv2.getPerspectiveTransform(
                anchors.astype(np.float32), params.reshape(4, 2).astype(np.float32)
            )
        except cv2.error:
            return None

    def residuals(params: np.ndarray) -> np.ndarray:
        Hc = build(params)
        if Hc is None:
            return np.full(samples.shape[0], RESIDUAL_CAP_PX)
        pts = _project(Hc, samples).astype(np.float32)
        ok = np.isfinite(pts).all(axis=1)
        pts[~ok] = -10
        vals = cv2.remap(
            capped,
            pts[:, 0].reshape(-1, 1),
            pts[:, 1].reshape(-1, 1),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        ).ravel()
        inside = ok & (pts[:, 0] >= 0) & (pts[:, 1] >= 0) & (pts[:, 0] < w) & (pts[:, 1] < h)
        return np.where(inside, vals, 0.0)

    start = _project(H, anchors).ravel()
    result = least_squares(residuals, start, loss="soft_l1", f_scale=2.0, diff_step=1e-3)
    Hr = build(result.x)
    if Hr is None or not np.isfinite(Hr).all() or abs(Hr[2, 2]) < 1e-12:
        return H
    return normalise_orientation(Hr.astype(float))


def measure(H: np.ndarray, frame: np.ndarray) -> CourtCandidate:
    """Score a court against a frame's own pixels.

    The line share is :func:`mikiri.segments.court_visibility`, the measure
    the segmenter already uses to say whether a frame shows the calibrated
    court, so a court found here and a court clicked are judged alike.
    """
    from mikiri.segments import court_line_samples, court_visibility

    h, w = frame.shape[:2]
    fine, _ = model_samples(FINE_SPACING_M)
    cand = CourtCandidate(H)
    cand.coverage = float(np.count_nonzero(_in_frame(H, fine, (h, w)))) / fine.shape[0]
    try:
        samples = court_line_samples(np.linalg.inv(H), w, h)
    except np.linalg.LinAlgError:
        return cand
    if samples.shape[0] == 0:
        return cand
    cand.line_share = court_visibility(frame, samples)
    found = cand.line_share * samples.shape[0]
    cand.evidence = float(found - MISS_WEIGHT * (samples.shape[0] - found))
    return cand


def _search(
    lines: list[ImageLine], fam_a: list[int], fam_b: list[int], shape: tuple[int, int]
) -> list[np.ndarray]:
    """Every court two lines of each family could be, the best supported first."""
    h, w = shape
    dist_a = _family_distance(lines, fam_a, shape)
    dist_b = _family_distance(lines, fam_b, shape)
    table, use_first, meta = _assignments()
    n_samples = use_first.shape[1]
    unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    found: list[tuple[float, int, np.ndarray]] = []
    min_side = 0.04 * h
    table_h = np.concatenate([table, np.ones((*table.shape[:-1], 1))], axis=-1)
    for ia, a1 in enumerate(fam_a):
        for a2 in fam_a[ia + 1 :]:
            for ib, b1 in enumerate(fam_b):
                for b2 in fam_b[ib + 1 :]:
                    corners = [
                        _intersect(lines[a1], lines[b1]),
                        _intersect(lines[a2], lines[b1]),
                        _intersect(lines[a2], lines[b2]),
                        _intersect(lines[a1], lines[b2]),
                    ]
                    if any(c is None for c in corners):
                        continue
                    quad = np.array(corners, dtype=np.float32)
                    if np.abs(quad).max() > 20 * max(h, w):
                        continue
                    sides = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
                    if sides.min() < min_side:
                        continue
                    if not cv2.isContourConvex(quad.reshape(-1, 1, 2)):
                        continue
                    S = cv2.getPerspectiveTransform(unit, quad).astype(float)
                    hom = table_h @ S.T
                    depth = hom[..., 2]
                    with np.errstate(divide="ignore", invalid="ignore"):
                        pts = hom[..., :2] / depth[..., None]
                    # A court corner behind the camera is a court folded
                    # through the horizon: the lines it draws are not a court.
                    proper = (depth[:, -4:] > 1e-6).all(axis=1)
                    proper &= _polygon_area(pts[:, -4:]) >= MIN_COURT_AREA * w * h
                    body = pts[:, :-4]
                    hit_a, inside = _lookup(dist_a, body)
                    hit_b, _ = _lookup(dist_b, body)
                    hits = np.where(use_first, hit_a, hit_b).sum(axis=1)
                    seen = inside.sum(axis=1)
                    score = hits - MISS_WEIGHT * (seen - hits)
                    ok = proper & (seen >= MIN_IN_FRAME * n_samples)
                    score = np.where(ok, score, -np.inf)
                    for t in np.argsort(-score)[:3]:
                        if np.isfinite(score[t]):
                            found.append((float(score[t]), int(t), S))
    found.sort(key=lambda f: -f[0])
    return [normalise_orientation(S @ _unit_to_court(meta[t])) for _, t, S in found[:KEEP]]


def court_distance(A: np.ndarray, B: np.ndarray, shape: tuple[int, int]) -> float:
    """How far apart two courts draw their lines, in pixels, over the part in the picture.

    Root mean square over the line samples either court puts inside the
    frame. The doubles corners would be the obvious thing to compare and are
    the wrong one: from eye level the far corners project past the horizon,
    and two fits a pixel apart on every visible line can put them hundreds of
    pixels apart.
    """
    samples, _ = model_samples(FINE_SPACING_M)
    keep = _in_frame(A, samples, shape) | _in_frame(B, samples, shape)
    if not keep.any():
        return float("inf")
    d = _project(A, samples[keep]) - _project(B, samples[keep])
    if not np.isfinite(d).all():
        return float("inf")
    return float(np.sqrt(np.mean(np.sum(d**2, axis=1))))


def detect_court(frame: np.ndarray) -> CourtDetection:
    """Search one frame for a badminton court.

    Args:
        frame: A BGR frame, or a grey one (which skips the grouping by floor
            colour and so searches every line together).

    Returns:
        The candidates, best first by the lines found less the lines missing,
        each refined and measured against the frame's pixels. A candidate is
        a hypothesis, not a finding: see the module docstring for why one
        frame's best is not to be believed without the others'.
    """
    mask = line_mask(frame)
    h, w = mask.shape
    lines = find_lines(mask)
    det = CourtDetection(lines=lines)
    if len(lines) < 4:
        return det
    candidates: list[CourtCandidate] = []
    for group in floor_groups(lines, frame):
        fam_a, fam_b = split_families(lines, group)
        fam_a = sorted(fam_a, key=lambda k: -lines[k].support)[:FAMILY_CAP]
        fam_b = sorted(fam_b, key=lambda k: -lines[k].support)[:FAMILY_CAP]
        if len(fam_a) < 2 or len(fam_b) < 2:
            continue
        seen: list[np.ndarray] = []
        for H in _search(lines, fam_a, fam_b, (h, w)):
            if any(court_distance(H, s, (h, w)) < SAME_COURT * h for s in seen):
                continue
            seen.append(H)
            candidates.append(measure(refine(H, mask), frame))
            if len(seen) >= REFINE:
                break
        if any(c.line_share >= SURE_SHARE for c in candidates):
            break
    candidates.sort(key=lambda c: -c.evidence)
    distinct: list[CourtCandidate] = []
    for cand in candidates:
        if all(
            court_distance(cand.court_to_image, o.court_to_image, (h, w)) >= SAME_COURT * h
            for o in distinct
        ):
            distinct.append(cand)
    det.candidates = distinct
    return det


def calibration_points(
    H: np.ndarray, shape: tuple[int, int]
) -> tuple[list[list[float]], list[list[float]]]:
    """Four painted intersections inside the frame that carry a court, and their metres.

    The rectangle of court lines that covers the most of the *picture* with
    all four corners in it, near-left, near-right, far-right, far-left.
    Points on paint and in the frame, so the stored calibration can be drawn
    over the video and checked by eye, which the doubles corners cannot when
    the near baseline is below the bottom edge.

    Largest in the picture and not on the court, because the position
    uncertainty downstream is propagated from these four points as if they
    had been clicked (:func:`mikiri.court.track_covariance`). From eye level
    the largest rectangle in metres is the far half of the court, squeezed
    into a strip a hundred pixels deep behind the net: four points there
    would claim the near court is known to no better than metres.

    Returns two empty lists when no such rectangle exists.
    """
    h, w = shape
    best: tuple[float, list[list[float]], list[list[float]]] = (0.0, [], [])
    for i, x1 in enumerate(MODEL_XS):
        for x2 in MODEL_XS[i + 1 :]:
            for j, y1 in enumerate(MODEL_YS):
                for y2 in MODEL_YS[j + 1 :]:
                    court = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
                    img = _project(H, court)
                    inside = (
                        np.isfinite(img).all()
                        and (img[:, 0] >= 0).all()
                        and (img[:, 1] >= 0).all()
                        and (img[:, 0] <= w - 1).all()
                        and (img[:, 1] <= h - 1).all()
                    )
                    if not inside:
                        continue
                    area = float(_polygon_area(img))
                    if area > best[0]:
                        best = (area, img.round(2).tolist(), court.round(4).tolist())
    return best[1], best[2]


def sample_frames(start: int, end: int, count: int = SAMPLE_FRAMES) -> list[int]:
    """Frame indices spread evenly across ``[start, end)``, clear of both ends."""
    span = max(end - start, 0)
    if span <= 0:
        return []
    count = min(count, span)
    return sorted({start + int((k + 0.5) * span / count) for k in range(count)})


def find_court(
    read_frame: Callable[[int], np.ndarray | None],
    frames: Sequence[int],
    check_cancel: Callable[[], None] | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> CourtProposal:
    """Propose a clip's court from several of its frames, or say why not.

    Args:
        read_frame: Returns the BGR frame at an index, or ``None``.
        frames: The indices to sample, as from :func:`sample_frames`.
        check_cancel: Called before every frame; raises to stop.
        progress: Called with a fraction and a message as frames are searched.

    Returns:
        A :class:`CourtProposal`. ``found`` is false, with the reason, when
        too few frames found a court, when they did not agree on one, or when
        the court they agreed on does not find its own lines on their median.
    """
    votes: list[tuple[int, CourtCandidate]] = []
    shape: tuple[int, int] | None = None
    sampled = 0
    for n, idx in enumerate(frames):
        if check_cancel is not None:
            check_cancel()
        if progress is not None:
            progress(n / max(len(frames), 1), f"Looking for the court, frame {n + 1}")
        frame = read_frame(idx)
        if frame is None:
            continue
        sampled += 1
        shape = frame.shape[:2]
        best = detect_court(frame).best
        if (
            best is not None
            and best.coverage >= MIN_COVERAGE
            and np.isfinite(best.line_share)
            and best.line_share >= MIN_VOTE_SHARE
        ):
            votes.append((idx, best))
    if shape is None or not votes:
        return CourtProposal(
            False,
            "No frame showed most of a court whose lines could be found.",
            sampled=sampled,
        )
    limit = SAME_COURT * shape[0]
    clusters: list[list[tuple[int, CourtCandidate]]] = []
    for vote in sorted(votes, key=lambda v: -v[1].line_share):
        for cluster in clusters:
            if court_distance(vote[1].court_to_image, cluster[0][1].court_to_image, shape) < limit:
                cluster.append(vote)
                break
        else:
            clusters.append([vote])
    clusters.sort(key=lambda c: (-len(c), -sum(v[1].line_share for v in c)))
    winner = clusters[0]
    rival = len(clusters[1]) if len(clusters) > 1 else 0
    counts = {"sampled": sampled, "voting": len(votes), "agreeing": len(winner), "rival": rival}
    if len(winner) < MIN_AGREEING:
        return CourtProposal(
            False,
            f"Only {len(winner)} of {sampled} frames found the same court; "
            f"{MIN_AGREEING} are needed before one is proposed.",
            **counts,
        )
    if len(winner) < RIVAL_FACTOR * rival:
        return CourtProposal(
            False,
            f"The frames disagree: {len(winner)} found one court and {rival} another, "
            "which is too close to choose between.",
            **counts,
        )
    # The median of the frames that agreed has the court and not the players,
    # so the last fit is to every line at once and not to what was unhidden.
    members = winner[:MEDIAN_FRAMES]
    if check_cancel is not None:
        check_cancel()
    if progress is not None:
        progress(1.0, "Fitting the court the frames agreed on")
    stack = [f for f in (read_frame(idx) for idx, _ in members) if f is not None]
    best_idx, best = members[0]
    H = best.court_to_image
    final = best
    if len(stack) >= 3:
        median = np.median(np.stack(stack), axis=0).astype(np.uint8)
        refit = measure(refine(H, line_mask(median)), median)
        # Kept only where it stayed the court the frames voted for: a refit
        # that wandered has found something else on a blurred picture.
        if court_distance(refit.court_to_image, H, shape) < limit and np.isfinite(refit.line_share):
            final = refit
    if not np.isfinite(final.line_share) or final.line_share < MIN_PROPOSAL_SHARE:
        return CourtProposal(
            False,
            f"The court {len(winner)} frames agreed on finds only "
            f"{final.line_share:.0%} of its own lines, too few to propose it.",
            **counts,
        )
    image_points, court_points = calibration_points(final.court_to_image, shape)
    if len(image_points) < 4:
        return CourtProposal(
            False, "No four court line crossings are inside the picture.", **counts
        )
    return CourtProposal(
        True,
        court_to_image=final.court_to_image,
        image_points=image_points,
        court_points=court_points,
        frame=best_idx,
        line_share=final.line_share,
        coverage=final.coverage,
        **counts,
    )
