"""In-memory state for one open project: the layer between the API and the maths.

A session owns the :class:`~mikiri.project.Project`, the video reader and
frame cache, the undo/redo history, and lazily computed derived data
(effective keypoints, angles, event suggestions).
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from mikiri.angles import ANGLE_NAMES, POSITION_NAMES, SEGMENT_NAMES, AngleTable, compute_angles
from mikiri.classify import LABELLED_EVIDENCE, TAGGABLE_SHOTS, name_shots_from_labels
from mikiri.coaching import coach as coach_advice
from mikiri.coaching import session_summary, top_cues
from mikiri.court import (
    COURT_LENGTH,
    DOUBLES_WIDTH,
    LONG_SERVICE_FROM_BASELINE,
    NET_Y,
    PRESETS,
    SHORT_SERVICE_FROM_NET,
    SINGLES_WIDTH,
    CourtCalibration,
    CourtTrack,
    build_track,
    compute_homography,
    court_to_image,
    court_uncertainty_grid,
    flip_end,
    preset_points,
    recover_camera,
)
from mikiri.doubles import doubles_summary
from mikiri.events import EventSuggestion, flight_time_s
from mikiri.export import ExportInputs, ExportOptions, export_pack
from mikiri.footwork import FootworkSeries, analyse_split_steps
from mikiri.history import (
    RECORD_VERSION,
    clip_key,
    load_history,
    merge_current,
    recorded_at,
    remember,
    sessions_for,
)
from mikiri.jobs import Job
from mikiri.keypoints import KEYPOINT_NAMES, KP, SKELETON_EDGES, body_height_px, swap_left_right
from mikiri.match import (
    ACTION_ADD_CONTACT,
    ACTION_CONFIRM_CONTACT,
    ACTION_CONFIRM_SERVER,
    ACTION_CONFIRM_WINNER,
    ACTION_DISMISS,
    ACTION_LABEL_SHOT,
    ACTION_MOVE_CONTACT,
    ACTION_REMOVE_CONTACT,
    ACTION_SEAM_NOT_CONTACT,
    ACTION_SET_RACKET_HAND,
    CONFIRMABLE,
    ISSUE_RACKET_HAND,
    ISSUE_SHUTTLE_SEAM,
    SIDES,
    Confirmation,
    MatchChain,
    SidePlayer,
    build_chain,
    gather_contacts,
    review_items,
)
from mikiri.movements import (
    PROFILES,
    MetricContext,
    assess,
    ensure_overrides_file,
    get_profile,
    load_overrides,
    preset_events,
    suggest_for_profile,
)
from mikiri.paths import exports_dir
from mikiri.pipeline import (
    RunRequest,
    TrackingResult,
    frame_cache_for,
)
from mikiri.project import (
    Calibration,
    ContactEdit,
    Correction,
    EventMarker,
    IssueDismissal,
    MatchReview,
    Project,
    RallyConfirmation,
    SeamVerdict,
    ShotLabel,
    SmoothingSettings,
    TrackedPlayer,
    TrackingRun,
    now_iso,
)
from mikiri.racket import RacketSeries, racket_series
from mikiri.rally import BoutSeries, segment_bouts
from mikiri.segments import STATE_PLAY
from mikiri.settings import Settings
from mikiri.smoothing import apply_corrections, interpolate_joint, smooth_keypoints
from mikiri.strokes import (
    StrokeSeries,
    apply_contact_edits,
    detect_strokes,
    drop_impossible_pairs,
    recover_alternation,
)
from mikiri.strokes import summarise as stroke_summary
from mikiri.tactics import tactics_summary, trends
from mikiri.tracking import SIDE_FAR
from mikiri.video import FrameCache, VideoInfo, VideoReader, fit_size, probe_video

if TYPE_CHECKING:  # imported where it is used, like the rest of the shuttle module
    from mikiri.shuttle import Seam, ShuttleTrack

#: The frame cache is filled ahead only this far on opening a clip: eight
#: minutes at 25 fps, which covers any clip a phone records and the start of
#: a long one; the rest is cached as it is scrubbed. Past this a match
#: broadcast turns into gigabytes of JPEGs the user never looks at.
PREFETCH_MAX_FRAMES = 12000
#: And never more than this many bytes of JPEG per opening, whatever the
#: frame count says.
PREFETCH_MAX_BYTES = 1_500_000_000
#: The answer that takes the last one back; the queue's, not the chain's.
ACTION_UNDO = "undo"
#: How many answers a session keeps to take back. Nobody undoes fifty.
MAX_REVIEW_UNDO = 50

#: Distance from the ankle keypoint to the floor plus the head keypoint offset,
#: subtracted from stature when calibrating from the athlete's height.
HEIGHT_TO_HEAD_ANKLE_CM = 7.5


@dataclass
class OtherPlayer:
    """A tracked person other than the subject, as the app displays them.

    Attributes:
        side: The half of the court this track is confined to.
        keypoints: ``(n, 26, 3)``, smoothed the way the subject's are.
        meta: Per-frame tracking diagnostics as plain dicts.
    """

    side: str | None
    keypoints: np.ndarray
    meta: list[dict]


def _found_share(meta: list[dict]) -> float | None:
    """Share of the frames the tracker looked at in which it found its person.

    Skipped frames are left out of both numerator and denominator: the tracker
    never looked, so they say nothing about whether the player was there.
    """
    looked = [m for m in meta if not m.get("skipped")]
    if not looked:
        return None
    return round(sum(1 for m in looked if not m.get("lost")) / len(looked), 3)


def _ellipse_axes(cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """95% semi-major and semi-minor axes in metres for ``(n, 2, 2)`` covariances."""
    from mikiri.geometry import NSIGMA_95, error_ellipse

    major, minor, _ = error_ellipse(cov, nsigma=NSIGMA_95)
    return major, minor


class ProjectSession:
    """One open clip with its analysis state."""

    MAX_HISTORY = 200

    def __init__(self, project: Project, settings: Settings) -> None:
        self.project = project
        self.settings = settings
        self.info: VideoInfo = project.video.to_info()
        self._reader: VideoReader | None = None
        self._frame_cache: FrameCache | None = None
        self._undo: list[str] = []
        self._redo: list[str] = []
        self._raw: np.ndarray | None = None
        self._eff: tuple[np.ndarray, np.ndarray] | None = None
        self._angles: AngleTable | None = None
        # Derived series are memoised because state() is returned by most
        # routes and each of these is now expensive enough to matter: without
        # this, one state() call recomputed the court track four times.
        self._track: CourtTrack | None = None
        self._racket: RacketSeries | None = None
        self._strokes: StrokeSeries | None = None
        self._footwork: FootworkSeries | None = None
        #: The kept sessions, read once per open project and dropped when the
        #: store changes; ``state()`` runs on every interaction.
        self._history: list[dict] | None = None
        self._others: list[OtherPlayer] | None = None
        self._other_tracks: list[CourtTrack | None] | None = None
        self._other_strokes: list[StrokeSeries | None] | None = None
        self._chain_strokes: tuple[StrokeSeries | None, list[StrokeSeries | None]] | None = None
        self._classifier: dict[str, dict] = {}
        #: What the review looked like before each answer, newest last, so
        #: an answer can be taken back whatever it changed. Kept for the
        #: open session only: the project file holds the answers, not the
        #: history of giving them.
        #: One step per answer: the review as it was, and the subject's
        #: racket hand, which lives on the project rather than in the
        #: review and would otherwise survive its own undo.
        self._review_undo: list[tuple[MatchReview, str]] = []
        self._match: MatchChain | None = None
        self.last_export: dict | None = None
        #: Why camera recovery from the net posts failed, if it did. The court
        #: calibration stays usable either way, so this is a note, not an error.
        self.court_camera_error: str | None = None
        self._launches_store: dict | None = None
        #: The rally-long shuttle track, one entry per stretch of play, and the
        #: turns found in it. Kept for the open session only and never written
        #: to the project: at 0.4 s a frame this is minutes of work, but it is
        #: a *measurement of the video*, so a stale copy loaded from disk
        #: against different tracking or a different trim would be worse than
        #: no copy at all. What survives a save is the user's verdicts on it,
        #: which are the part no re-run can reproduce.
        self._shuttle_tracks: list[ShuttleTrack] | None = None
        self._seams: list[Seam] | None = None
        self.lock = threading.RLock()

    # -- opening ---------------------------------------------------------

    @classmethod
    def open_video(cls, path: str | Path, settings: Settings) -> ProjectSession:
        """Open a video; if a project file sits next to it, that project is loaded."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"video not found: {p}")
        if p.suffix.lower() == ".json":
            return cls.open_project(p, settings)
        info = probe_video(p)
        fresh = Project.for_video(info)
        existing = fresh.default_path()
        if existing.exists():
            try:
                project = Project.load(existing)
                project.video.path = str(p)
                return cls(project, settings)
            except (OSError, ValueError):
                pass
        return cls(fresh, settings)

    @classmethod
    def open_project(cls, path: str | Path, settings: Settings) -> ProjectSession:
        """Open a ``.mikiri.json`` file, locating the video next to it if it moved."""
        p = Path(path)
        project = Project.load(p)
        video = Path(project.video.path)
        if not video.exists():
            candidate = p.with_name(video.name)
            if candidate.exists():
                project.video.path = str(candidate)
            else:
                raise FileNotFoundError(
                    f"video {video} referenced by the project was not found; put it next to the project file"
                )
        return cls(project, settings)

    # -- basic accessors -------------------------------------------------

    @property
    def id(self) -> str:
        """Project id."""
        return self.project.id

    @property
    def reader(self) -> VideoReader:
        """Lazy video reader."""
        if self._reader is None:
            self._reader = VideoReader(self.info.path, self.info)
        return self._reader

    @property
    def frame_cache(self) -> FrameCache:
        """Lazy per-video JPEG cache."""
        if self._frame_cache is None:
            self._frame_cache = frame_cache_for(self.info.path, self.settings)
        return self._frame_cache

    def frame_size(self) -> tuple[int, int]:
        """Size of cached/served frames."""
        w, h, _ = fit_size(self.info.width, self.info.height, self.settings.frame_cache_longest)
        return w, h

    def frame_jpeg(self, idx: int) -> bytes | None:
        """JPEG for frame ``idx`` (cached on first access)."""
        if idx < 0 or idx >= max(self.info.n_frames, 1):
            return None
        data = self.frame_cache.get(idx)
        if data:
            return data
        frame = self.reader.read(idx)
        if frame is None:
            return None
        return self.frame_cache.put(idx, frame)

    def prefetch_frames(
        self,
        check_cancel: Callable[[], None] | None = None,
        progress: Callable[[float, str], None] | None = None,
    ) -> int:
        """Decode the clip once (own capture) and fill the JPEG cache, up to a budget.

        Also verifies the frame count: containers sometimes lie, so the count
        and duration are corrected to what the decoder actually produced --
        but only when the whole clip was decoded. The budget is what stops a
        55-minute broadcast from turning into eight gigabytes of JPEGs before
        the user has scrubbed anywhere; past it frames are cached as they
        are asked for. Returns the number of frames decoded.
        """
        cache = self.frame_cache
        expected = max(self.info.n_frames, 1)
        n = 0
        written = 0
        complete = False
        with VideoReader(self.info.path, self.info) as reader:
            for idx, frame in reader.iter_all():
                if check_cancel is not None:
                    check_cancel()
                if not cache.has(idx):
                    written += len(cache.put(idx, frame))
                n = idx + 1
                if progress is not None and idx % 25 == 0:
                    progress(min(n / expected, 0.99), f"Caching frame {idx}")
                if n >= PREFETCH_MAX_FRAMES or written >= PREFETCH_MAX_BYTES:
                    break
            else:
                complete = True
        if complete and n > 0 and n != self.info.n_frames:
            with self.lock:
                self.info.n_frames = n
                self.info.duration_s = n / self.info.fps if self.info.fps > 0 else 0.0
                self.project.video.n_frames = n
                self.project.video.duration_s = self.info.duration_s
                self.project.trim_end = min(self.project.trim_end, n - 1)
                self.project.trim_start = min(self.project.trim_start, self.project.trim_end)
        if progress is not None:
            progress(1.0, f"Cached {n} frames")
        return n

    def close(self) -> None:
        """Release the reader."""
        if self._reader is not None:
            self._reader.close()

    # -- history ---------------------------------------------------------

    def _snapshot(self) -> None:
        state = json.dumps(
            {
                "events": [e.model_dump() for e in self.project.events],
                "corrections": [c.model_dump() for c in self.project.corrections],
            }
        )
        self._undo.append(state)
        if len(self._undo) > self.MAX_HISTORY:
            self._undo.pop(0)
        self._redo.clear()

    def _restore(self, state: str) -> None:
        data = json.loads(state)
        self.project.events = [EventMarker(**e) for e in data["events"]]
        self.project.corrections = [Correction(**c) for c in data["corrections"]]
        self._invalidate()

    def _current(self) -> str:
        return json.dumps(
            {
                "events": [e.model_dump() for e in self.project.events],
                "corrections": [c.model_dump() for c in self.project.corrections],
            }
        )

    def undo(self) -> bool:
        """Revert the last event/correction change."""
        with self.lock:
            if not self._undo:
                return False
            self._redo.append(self._current())
            self._restore(self._undo.pop())
            return True

    def redo(self) -> bool:
        """Re-apply the last undone change."""
        with self.lock:
            if not self._redo:
                return False
            self._undo.append(self._current())
            self._restore(self._redo.pop())
            return True

    # -- derived data ----------------------------------------------------

    @property
    def _launches(self) -> dict | None:
        """Shuttle launches keyed by contact frame, once the search has run.

        Expensive (it decodes video), so it is never computed implicitly: the
        UI asks for it, and it survives the ordinary invalidations because a
        small pose change does not move a contact past the frame tolerance
        ``name_shots`` matches with. Assigning to it drops the memoised stroke
        series, since the names have to be reattached.
        """
        return self._launches_store

    @_launches.setter
    def _launches(self, value: dict | None) -> None:
        self._launches_store = value
        self._strokes = None
        self._match = None

    def _invalidate(self) -> None:
        """Drop everything derived from the keypoints."""
        self._eff = None
        self._angles = None
        self._others = None
        self._invalidate_derived()

    def _invalidate_derived(self) -> None:
        """Drop the memoised series, without recomputing the keypoints.

        The track depends on the events (they mark the flights that are
        interpolated rather than measured), on the court, on the trim and on
        the confidence threshold; the racket series depends on the scale
        calibration; the strokes depend on all of those. Anything that changes
        one of them must land here or the panels go quietly stale.

        Shuttle launches deliberately survive: they cost a video decode, and
        they are matched to strokes by frame with a tolerance, so a small
        change does not move a contact out from under one. The rally-long
        shuttle track survives for the stronger version of the same reason: it
        is a measurement of the video's own pixels, indexed by absolute frame,
        and nothing here changes what was in those pixels. Even a re-track
        leaves it standing -- that changes which stretches would be searched
        next time and how the players are masked out, not what was seen in the
        frames already searched.
        """
        self._track = None
        self._racket = None
        self._strokes = None
        self._footwork = None
        self._other_tracks = None
        self._other_strokes = None
        self._chain_strokes = None
        self._match = None

    def raw_keypoints(self) -> np.ndarray | None:
        """Raw tracked keypoints ``(n, 26, 3)`` or ``None`` before tracking."""
        if self._raw is None:
            self._raw = self.project.get_keypoints()
        return self._raw

    @property
    def pose_start(self) -> int:
        """Absolute frame index of the first tracked frame."""
        return self.project.tracking.start if self.project.tracking else 0

    def _relative_corrections(self) -> dict[tuple[int, int], tuple[float, float]]:
        raw = self.raw_keypoints()
        n = 0 if raw is None else raw.shape[0]
        start = self.pose_start
        out: dict[tuple[int, int], tuple[float, float]] = {}
        for c in self.project.corrections:
            rel = c.frame - start
            if 0 <= rel < n:
                out[(rel, c.joint)] = (c.x, c.y)
        return out

    def corrected_keypoints(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Swapped and corrected (but not smoothed) keypoints with the corrected mask."""
        raw = self.raw_keypoints()
        if raw is None:
            return None
        kp = swap_left_right(raw) if self.project.swap_lr else raw
        return apply_corrections(kp, self._relative_corrections())

    def effective_keypoints(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Keypoints as displayed: swapped, corrected and smoothed."""
        if self._eff is not None:
            return self._eff
        corrected = self.corrected_keypoints()
        if corrected is None:
            return None
        kp, mask = corrected
        sm = self.project.smoothing
        kp = smooth_keypoints(
            kp,
            sm.method,
            self.info.fps,
            conf_thr=self.project.conf_threshold,
            pinned=mask,
            window=sm.window,
            polyorder=sm.polyorder,
            cutoff_hz=sm.cutoff_hz,
            order=sm.order,
        )
        self._eff = (kp.astype(np.float32), mask)
        return self._eff

    # -- the other players -----------------------------------------------

    @property
    def subject_side(self) -> str | None:
        """Which side of the net the subject stood on, when the run knew the court."""
        return self.project.tracking.side if self.project.tracking else None

    def others(self) -> list[OtherPlayer]:
        """Everyone tracked besides the subject, smoothed the way the subject is.

        Neither the left/right swap nor the corrections apply: the swap says
        how the camera sees the subject, and a player facing the other way is
        seen the other way round; corrections are the user's edits of the
        subject's joints. Empty before tracking, and for a run that tracked
        the subject alone.
        """
        if self._others is not None:
            return self._others
        sm = self.project.smoothing
        out: list[OtherPlayer] = []
        for stored in self.project.others:
            raw = stored.get_keypoints()
            if raw is None:
                continue
            kp = smooth_keypoints(
                raw,
                sm.method,
                self.info.fps,
                conf_thr=self.project.conf_threshold,
                pinned=np.zeros(raw.shape[:2], dtype=bool),
                window=sm.window,
                polyorder=sm.polyorder,
                cutoff_hz=sm.cutoff_hz,
                order=sm.order,
            )
            out.append(OtherPlayer(stored.side, kp.astype(np.float32), stored.frame_meta or []))
        self._others = out
        return out

    def other_tracks(self) -> list[CourtTrack | None]:
        """Court tracks of the other players, each in that player's own frame.

        Aligned with :meth:`others`. ``None`` entries without a court, which
        cannot happen for a track that exists -- the other player is only ever
        found through the court -- but the calibration can be cleared later.
        """
        others = self.others()
        H = self.homography()
        if H is None or not others:
            return [None] * len(others)
        if self._other_tracks is not None:
            return self._other_tracks
        calib = self.project.court
        camera = calib.camera if (calib is not None and calib.has_camera()) else None
        self._other_tracks = [
            build_track(
                o.keypoints,
                H,
                self.info.fps,
                self.project.conf_threshold,
                None,
                camera=camera,
                calibration=calib,
                far_end=o.side == SIDE_FAR,
            )
            for o in others
        ]
        return self._other_tracks

    def players_summary(self) -> list[dict]:
        """One entry per tracked person, the subject first.

        Says which side each one stood on, how often the tracker found them
        in the frames it looked at, so the UI can tell a player who was barely
        there from one who was tracked throughout, and which hand their
        contacts were read from -- with ``hand_known`` false while that is the
        right-handed assumption rather than the user's answer.
        """
        if self.project.tracking is None:
            return []
        answered = self.project.match_review.racket_hands

        def hand(side: str | None) -> dict:
            return {
                "racket_hand": self.racket_hand_for(side),
                "hand_known": side in answered,
            }

        out = [
            {
                "side": self.subject_side,
                "subject": True,
                "found_share": _found_share(self.project.frame_meta or []),
                **hand(self.subject_side),
            }
        ]
        for o in self.others():
            out.append(
                {
                    "side": o.side,
                    "subject": False,
                    "found_share": _found_share(o.meta),
                    **hand(o.side),
                }
            )
        return out

    def angles(self) -> AngleTable | None:
        """Angle table for the effective keypoints."""
        if self._angles is not None:
            return self._angles
        eff = self.effective_keypoints()
        if eff is None:
            return None
        self._angles = compute_angles(eff[0], self.project.conf_threshold)
        return self._angles

    @property
    def profile(self):
        """The project's movement profile."""
        return get_profile(self.project.movement)

    def assessment(self) -> dict | None:
        """Compare the clip with the movement profile's reference bands."""
        eff = self.effective_keypoints()
        table = self.angles()
        if eff is None or table is None:
            return None
        start = self.pose_start
        events = {e.name: e.frame - start for e in self.project.events}
        ctx = MetricContext(
            table,
            eff[0],
            self.info.fps,
            events,
            racket_hand=self.racket_hand_for(self.subject_side),
            lead_leg=self.project.lead_leg,
            px_per_cm=self.px_per_cm(),
            conf_thr=self.project.conf_threshold,
        )
        try:
            ensure_overrides_file()
        except OSError:
            pass
        return assess(self.profile, ctx, load_overrides())

    def suggestions(self) -> list[EventSuggestion]:
        """Automatic event suggestions for the movement profile (absolute frames)."""
        eff = self.effective_keypoints()
        if eff is None:
            return []
        out = suggest_for_profile(self.profile, eff[0], self.info.fps, self.project.conf_threshold)
        for s in out:
            s.frame += self.pose_start
        return out

    # -- court and footwork ----------------------------------------------

    def homography(self) -> np.ndarray | None:
        """Image-to-court homography from the stored calibration, or ``None``."""
        cal = self.project.court
        if cal is None or not cal.is_valid():
            return None
        try:
            H, _ = compute_homography(cal.image_points, cal.court_points)
        except ValueError:
            return None
        return H

    def set_court(
        self,
        preset: str,
        image_points: list[list[float]],
        court_points: list[list[float]] | None = None,
        frame: int | None = None,
        post_tops: list[list[float]] | None = None,
        source: str = "clicked",
        detection: dict | None = None,
    ) -> CourtCalibration:
        """Store a court calibration from clicked image points (raises ``ValueError``).

        ``source`` and ``detection`` record a court that was proposed by
        :meth:`find_court` and accepted, rather than clicked.

        ``post_tops`` is the optional pair of net-post tops. When both are given
        the camera's position and height are recovered from them, which corrects
        the off-plane ankle bias and unlocks heights in metres. Bad post clicks
        never invalidate the court itself: the calibration is stored either way
        and ``camera`` is simply left unset.
        """
        if court_points is None:
            if preset not in PRESETS:
                raise ValueError(f"unknown court preset {preset!r}")
            court_points = preset_points(preset)
        pts = [[float(x), float(y)] for x, y in image_points]
        if len(pts) != len(court_points) or len(pts) < 4:
            raise ValueError(f"expected {len(court_points)} clicked points, got {len(pts)}")
        H, err = compute_homography(pts, court_points)
        tops = [[float(x), float(y)] for x, y in (post_tops or [])]
        calib = CourtCalibration(
            image_points=pts,
            court_points=[[float(x), float(y)] for x, y in court_points],
            preset=preset,
            frame=frame,
            reprojection_error_m=round(float(err), 4),
            post_tops_image=tops,
            source="detected" if source == "detected" else "clicked",
            detection=detection if source == "detected" else None,
        )
        if len(tops) >= 2:
            try:
                calib.camera = recover_camera(calib, H)
            except ValueError as exc:
                # A misclick should degrade the feature, not the calibration.
                self.court_camera_error = str(exc)
            else:
                self.court_camera_error = None
        else:
            self.court_camera_error = None
        with self.lock:
            self.project.court = calib
            self._invalidate()
            return self.project.court

    def find_court(
        self,
        check_cancel: Callable[[], None] | None = None,
        progress: Callable[[float, str], None] | None = None,
    ) -> dict:
        """Look for the court in the trimmed range and return a proposal, storing nothing.

        The proposal is for the user to accept or decline on sight of it drawn
        over the video; accepting is a call to :meth:`set_court` with the
        points it carries. Nothing is stored here on purpose: a court the
        frames agreed on can still be the wrong court, and only the person
        who filmed it can say (see :mod:`mikiri.courtfind`).
        """
        from mikiri.courtfind import find_court, sample_frames

        frames = sample_frames(self.project.trim_start, self.project.trim_end + 1)
        with VideoReader(self.info.path, self.info) as reader:
            return find_court(reader.read, frames, check_cancel, progress).to_dict()

    def clear_court(self) -> None:
        """Remove the court calibration."""
        with self.lock:
            self.project.court = None
            self.court_camera_error = None
            self._invalidate()

    def flights(self) -> list[tuple[int, int]]:
        """``(takeoff, landing)`` relative frame pairs from the marked events."""
        start = self.pose_start
        t = next((e.frame - start for e in self.project.events if e.name == "takeoff"), None)
        land = next((e.frame - start for e in self.project.events if e.name == "landing"), None)
        if t is None or land is None or land <= t:
            return []
        return [(t, land)]

    def court_track(self) -> CourtTrack | None:
        """Footwork track in court metres, ``None`` without pose or calibration."""
        H = self.homography()
        eff = self.effective_keypoints()
        if H is None or eff is None:
            return None
        if self._track is not None:
            return self._track
        calib = self.project.court
        camera = calib.camera if (calib is not None and calib.has_camera()) else None
        self._track = build_track(
            eff[0],
            H,
            self.info.fps,
            self.project.conf_threshold,
            self.flights(),
            camera=camera,
            calibration=calib,
            far_end=self.subject_side == SIDE_FAR,
        )
        return self._track

    def _camera_frame(self, track: CourtTrack | None, far_end: bool) -> list | None:
        """A track's positions as the shared map draws them: the camera's frame.

        A far-end player's track is kept in their own frame so the footwork
        figures mean the same for both players; the map shows both players on
        one court, so it is flipped back here.
        """
        if track is None:
            return None
        pos = flip_end(track.positions) if far_end else track.positions
        return [
            None if not np.isfinite(pt).all() else [round(float(pt[0]), 3), round(float(pt[1]), 3)]
            for pt in pos
        ]

    def camera_view(self) -> dict | None:
        """How the camera looks at the court, and which metrics that supports.

        ``None`` until the net posts have been clicked, because without them
        the camera's position is unknown and the question cannot be answered.
        """
        calib = self.project.court
        if calib is None or not calib.has_camera():
            return None
        from mikiri.geometry import view_class

        return view_class(calib.camera)

    def court_uncertainty(self) -> dict | None:
        """Error ellipses across the court for display, or ``None`` without calibration.

        Returns a payload of court points, 95%-coverage semi-axes in metres and
        the ellipse angle in degrees, ready for the browser to draw.
        """
        H = self.homography()
        if H is None:
            return None
        from mikiri.geometry import NSIGMA_95, error_ellipse

        grid, cov = court_uncertainty_grid(H, self.project.court)
        major, minor, angle = error_ellipse(cov, nsigma=NSIGMA_95)
        ok = np.isfinite(major) & np.isfinite(minor) & np.isfinite(angle)
        return {
            "points": [[round(float(x), 2), round(float(y), 2)] for x, y in grid[ok]],
            "major_m": [round(float(v), 3) for v in major[ok]],
            "minor_m": [round(float(v), 3) for v in minor[ok]],
            "angle_deg": [round(float(np.degrees(v)), 1) for v in angle[ok]],
            "coverage": "95%",
        }

    def coaching(self, limit: int | None = None) -> list[dict] | None:
        """Ranked coaching advice for this clip, or ``None`` without a court.

        Advice needs court metres to say anything about position, so it appears
        only once the court is calibrated.

        Args:
            limit: How many cues to keep. The panel passes ``None`` and gets the
                capped headline set, because a wall of feedback is worse than
                three things to work on; the export pack asks for everything,
                because that is where the complete record belongs.
        """
        track = self.court_track()
        if track is None or not track.metrics:
            return None
        strokes = self.strokes()
        advice = coach_advice(
            track.metrics,
            stroke_summary(strokes) if strokes is not None else None,
            level=self.project.coach_level,
            bouts=self.bouts_summary(),
        )
        if limit is not None and limit <= 0:
            return [a.to_dict() for a in advice]
        return [a.to_dict() for a in top_cues(advice)]

    def footwork(self) -> FootworkSeries | None:
        """Split steps and the moves they prepared, or ``None`` without a court.

        Needs court speed to know what a move is, so it appears with the
        calibration. Memoised like the other derived series: the running median
        behind the split-step signal costs about 10 ms on a forty-second clip,
        and ``state()`` is called on every interaction.
        """
        if self._footwork is not None:
            return self._footwork
        track = self.court_track()
        eff = self.effective_keypoints()
        if track is None or eff is None:
            return None
        self._footwork = analyse_split_steps(eff[0], track, self.project.conf_threshold)
        return self._footwork

    def footwork_summary(self) -> dict | None:
        """JSON-friendly split-step figures, or ``None`` without a court."""
        f = self.footwork()
        return None if f is None else f.summary()

    def play_mask(self) -> np.ndarray | None:
        """Per-pose-frame mask of the clip states, True where the clip is playing.

        ``None`` when the run was not segmented, which leaves every consumer on
        the behaviour it had before segmentation existed.
        """
        runs = getattr(self.project.tracking, "segments", None)
        kp = self.raw_keypoints()
        if not runs or kp is None:
            return None
        n = int(kp.shape[0])
        offset = self.pose_start
        mask = np.zeros(n, dtype=bool)
        for run in runs:
            if run.get("state") != STATE_PLAY:
                continue
            lo = max(0, int(run["start"]) - offset)
            hi = min(n, int(run["end"]) - offset + 1)
            if hi > lo:
                mask[lo:hi] = True
        return mask

    def cuts(self) -> list[int]:
        """Pose-frame indices of the first frame after each cut in the tracked range."""
        cuts = getattr(self.project.tracking, "cuts", None) or []
        kp = self.raw_keypoints()
        if kp is None:
            return []
        n = int(kp.shape[0])
        offset = self.pose_start
        return [int(c) - offset for c in cuts if 0 < int(c) - offset < n]

    def bouts(self) -> BoutSeries | None:
        """Bouts of play and the rests between them, or ``None`` without a court.

        Segmenting needs court speed, so it appears with the calibration. It is
        what turns whole-clip totals into the per-rally figures the reference
        bands are actually about.
        """
        track = self.court_track()
        if track is None:
            return None
        return segment_bouts(track, self.strokes(), play_mask=self.play_mask(), cuts=self.cuts())

    def bouts_summary(self) -> dict | None:
        """JSON-friendly bout figures, or ``None`` without a court."""
        b = self.bouts()
        return None if b is None else b.summary()

    # -- the rally chain ---------------------------------------------------

    def racket_hand_for(self, side: str | None) -> str:
        """Which hand the player on ``side`` holds the racket in.

        The user's answer where there is one, then the subject's project
        option for the subject's own side, and ``"right"`` otherwise -- an
        assumption, and the reason the queue asks.

        **Nothing here is inferred from the pose, and that is measured.** The
        obvious estimator is that the racket wrist is the faster one at the
        swings, and on the four benchmark players whose hand is known (three
        left-handers and one right-hander) it votes left on 47% to 55% of
        each player's sixty fastest swings -- a coin flip, with no margin to
        set a threshold in. Whole-clip statistics are no better: peak wrist
        speed picks left for all four, so it separates the hands not at all
        and merely reproduces its own bias. The pose model's left and right
        are stable enough for it (its shoulder order flips 1.4 to 6.9 times
        per hundred frames, and follows the player's facing as it should), so
        the failure is in the signal and not the labelling: at 160 to 420
        pixels of body height the non-racket arm swings for balance about as
        fast as the racket arm swings at the shuttle. Asking is therefore the
        only defendable answer, per ``docs/tactical.md``.

        **Asking the shuttle which wrist it arrives at was tried and fails**,
        which is worth knowing because the idea is a good one and the failure
        is not where anyone would look for it. It is right on the broadcast
        and backwards on both players of ``lindan_rally``, where the votes are
        cast by LED advertising panels rather than by the shuttle: those
        boards change their content, so they present motion and a brightness
        rise at once, and at eye level they sit at the players' own height. A
        withholding rule that tests whether the vote is decisive cannot catch
        that, because a fixed bias votes decisively. See ``docs/strokes.md``.
        """
        answered = self.project.match_review.racket_hands.get(side or "")
        if answered in ("right", "left"):
            return answered
        # ``None`` is the subject on a clip with no court, where there is no
        # side to be on and the project option is the only answer there is.
        if side is None or side == self.subject_side:
            return self.project.racket_hand
        return "right"

    def set_racket_hand(self, side: str, hand: str) -> None:
        """Record which hand a side's player holds the racket in."""
        if hand not in ("right", "left"):
            raise ValueError(f"a racket hand is right or left, not {hand!r}")
        if side not in SIDES:
            raise ValueError(f"unknown side {side!r}")
        with self.lock:
            self.project.match_review.racket_hands[side] = hand  # type: ignore[assignment]
            # The subject's hand is one fact with two homes: the biomechanical
            # panels read the project option, so an answer here has to reach it
            # or the two would disagree about the same player.
            if side == self.subject_side:
                self.project.racket_hand = hand  # type: ignore[assignment]
            self._invalidate_derived()

    def other_strokes(self) -> list[StrokeSeries | None]:
        """Detected contacts of each other player, aligned with :meth:`others`.

        The same detector as the subject's, on their own court track so the
        zones are in their own frame, and with that side's racket hand from
        :meth:`racket_hand_for` -- the user's answer where the queue has one
        and the right hand until it does. No contact height in metres, for
        the reason given in :meth:`strokes`.
        """
        if self._other_strokes is not None:
            return self._other_strokes
        out: list[StrokeSeries | None] = []
        for o, track in zip(self.others(), self.other_tracks()):
            if track is None:
                out.append(None)
                continue
            out.append(
                detect_strokes(
                    o.keypoints,
                    self.info.fps,
                    None,
                    self.racket_hand_for(o.side),
                    self.project.conf_threshold,
                    track=track,
                )
            )
        self._other_strokes = out
        return out

    def chain_strokes(self) -> tuple[StrokeSeries | None, list[StrokeSeries | None]]:
        """The contacts the rally chain runs over: rejected, recovered, then edited.

        :meth:`strokes` and :meth:`other_strokes` are what the detector found,
        and they are what the biomechanical figures use. The chain knows two
        things more, both of which need the other player, and they run in this
        order because each depends on the one before:

        1. :func:`mikiri.strokes.drop_impossible_pairs` throws out the peaks
           the shuttle could not have reached -- the receiver's reaction to a
           shot, read as a hit a fifth of a second after the real one.
        2. :func:`mikiri.strokes.recover_alternation` then finds the hits a
           small, foreshortened player's signal was too flat to clear the
           detector with, because contacts alternate. Running it first would
           have it reason from contacts that never happened.

        Recovered contacts are marked, carry their weak evidence, and are
        raised as questions by the chain. The subject's footwork numbers never
        see any of it.
        """
        if self._chain_strokes is not None:
            return self._chain_strokes
        subject = self.strokes()
        others = list(self.other_strokes())
        eff = self.effective_keypoints()
        # Both rules reason from one player on each side taking turns. With a
        # partner on either side a missing hit may be the partner's, so the
        # rule has nothing to say and both are left out of doubles.
        if subject is not None and eff is not None and len(others) == 1:
            for k, (o, track, series) in enumerate(zip(self.others(), self.other_tracks(), others)):
                if series is None or track is None:
                    continue
                mine = self.court_track()
                # Both tracks are in their own player's frame, where each
                # defends y = 0; flipping one puts the pair on one court, and
                # the distance between them is then metres of shuttle flight.
                shared = (
                    None if mine is None else mine.positions,
                    flip_end(track.positions),
                )
                subject, others[k] = drop_impossible_pairs(subject, series, shared, self.info.fps)
                subject, others[k] = recover_alternation(
                    subject,
                    others[k],
                    (eff[0], o.keypoints),
                    self.info.fps,
                    (self.racket_hand_for(self.subject_side), self.racket_hand_for(o.side)),
                    self.project.conf_threshold,
                    (mine, track),
                    positions=shared,
                )
        # The user's word comes last and outranks both detection and recovery.
        review = self.project.match_review
        if review.contact_edits:
            fps = self.info.fps
            start = self.pose_start

            def edits_for(side: str | None) -> list:
                return [e for e in review.contact_edits if e.side == side]

            if subject is not None and eff is not None and self.subject_side is not None:
                subject = apply_contact_edits(
                    subject,
                    edits_for(self.subject_side),
                    eff[0],
                    self.racket_hand_for(self.subject_side),
                    self.project.conf_threshold,
                    fps,
                    start,
                    track=self.court_track(),
                )
            for k, (o, track) in enumerate(zip(self.others(), self.other_tracks())):
                if others[k] is None or o.side is None:
                    continue
                others[k] = apply_contact_edits(
                    others[k],
                    edits_for(o.side),
                    o.keypoints,
                    self.racket_hand_for(o.side),
                    self.project.conf_threshold,
                    fps,
                    start,
                    track=track,
                )

        # Then the player's own labels name what they can defend. Per player,
        # because a label from one player says nothing about the other.
        self._classifier = {}
        start = self.pose_start

        def labels_for(side: str | None) -> dict[int, str]:
            return {
                int(lab.frame) - start: lab.shot for lab in review.shot_labels if lab.side == side
            }

        if subject is not None and eff is not None and self.subject_side is not None:
            subject, report = name_shots_from_labels(
                subject,
                labels_for(self.subject_side),
                eff[0],
                self.info.fps,
                self.racket_hand_for(self.subject_side),
                self.project.conf_threshold,
                self.court_track(),
            )
            self._classifier[self.subject_side] = report
        for k, (o, track) in enumerate(zip(self.others(), self.other_tracks())):
            if others[k] is None or o.side is None:
                continue
            others[k], report = name_shots_from_labels(
                others[k],
                labels_for(o.side),
                o.keypoints,
                self.info.fps,
                self.racket_hand_for(o.side),
                self.project.conf_threshold,
                track,
            )
            self._classifier[o.side] = report
        self._chain_strokes = (subject, others)
        return self._chain_strokes

    def tactics(self) -> dict:
        """What was played and whether it worked, from the chain, with provenance."""
        return tactics_summary(self.match(), self.info.fps)

    def classifier_report(self) -> dict[str, dict]:
        """Per side: what the labels can name and the per-pair accuracy it rests on."""
        self.chain_strokes()
        return self._classifier

    def label_shot(self, frame: int, side: str, shot: str) -> None:
        """Record what shot the contact of ``side`` nearest ``frame`` was.

        One label per contact: a later label at the same frame replaces the
        earlier one. Raises ``ValueError`` for a side or a shot the tagger
        does not offer.
        """
        if side not in SIDES:
            raise ValueError(f"no such side {side!r}")
        if shot not in TAGGABLE_SHOTS:
            raise ValueError(f"{shot!r} is not a shot the tagger offers")
        with self.lock:
            review = self.project.match_review
            review.shot_labels = [
                lab
                for lab in review.shot_labels
                if not (lab.side == side and lab.frame == int(frame))
            ]
            review.shot_labels.append(ShotLabel(frame=int(frame), side=side, shot=shot))  # type: ignore[arg-type]
            self._chain_strokes = None
            self._match = None

    def tagging(self) -> dict:
        """Every contact the chain runs over, with its label if it has one.

        The tagger walks this list; it is the labelling pass the classifier
        trains on, and every row shows what the app would call the contact
        today so the user can see the model change as they label.
        """
        subject, others = self.chain_strokes()
        start = self.pose_start
        rows: list[dict] = []

        def add(side: str | None, series: StrokeSeries | None) -> None:
            if series is None or side is None:
                return
            for s in series.strokes:
                rows.append(
                    {
                        "frame": int(s.frame) + start,
                        "side": side,
                        "descriptor": s.descriptor(),
                        "shot": s.shot,
                        "how": "labelled"
                        if s.evidence == LABELLED_EVIDENCE
                        else ("classifier" if s.shot else None),
                        "confidence": s.shot_confidence,
                    }
                )

        add(self.subject_side, subject)
        for o, series in zip(self.others(), others):
            add(o.side, series)
        rows.sort(key=lambda r: (r["frame"], r["side"]))
        n_labelled = sum(1 for r in rows if r["how"] == "labelled")
        return {
            "contacts": rows,
            "n_labelled": n_labelled,
            "n_contacts": len(rows),
            "shots": list(TAGGABLE_SHOTS),
            "classifier": self.classifier_report(),
        }

    def rallies(self) -> BoutSeries | None:
        """Bouts of play by *either* side: the rallies the chain runs over.

        :meth:`bouts` follows the subject alone, which is what the footwork
        figures need. A rally is over when nobody is playing, so with the
        other player tracked their movement and contacts count too.

        The clip states veto here as they do for :meth:`bouts`, and it matters
        more: :mod:`mikiri.match` builds one rally per bout, so two points
        merged into one bout become one rally with two serves in it, and the
        constraint chain then has to explain a score that moved twice.
        """
        track = self.court_track()
        if track is None:
            return None
        subject, other_series = self.chain_strokes()
        others = [(t, s) for t, s in zip(self.other_tracks(), other_series) if t is not None]
        return segment_bouts(
            track, subject, play_mask=self.play_mask(), others=others, cuts=self.cuts()
        )

    def side_players(self) -> list[SidePlayer]:
        """Every tracked player as the chain sees them, the subject first.

        Empty without a court or a side for the subject; a player without a
        side or a track is left out, since the chain has nothing to hang
        them on.
        """
        track = self.court_track()
        if track is None or self.subject_side is None:
            return []
        subject, other_series = self.chain_strokes()
        players = [SidePlayer(self.subject_side, 0, subject, track)]
        for k, (o, ot, os) in enumerate(
            zip(self.others(), self.other_tracks(), other_series), start=1
        ):
            if o.side is not None and ot is not None:
                players.append(SidePlayer(o.side, k, os, ot))
        return players

    def doubles(self) -> dict | None:
        """Formation and its fit to the pair's own shots, for each side with two tracks.

        ``None`` unless the run tracked two people on at least one side. The
        contacts are the chain's -- partners' swings at one shuttle already
        merged into one contact for the side -- and the frames are the pose
        array's.
        """
        players = self.side_players()
        if not players:
            return None
        sides: dict[str, list] = {}
        for p in players:
            sides.setdefault(p.side, []).append(p.track)
        if all(len(t) < 2 for t in sides.values()):
            return None
        contacts = gather_contacts(players, self.info.fps)
        out = doubles_summary(
            sides, contacts, self.info.fps, play_mask=self.play_mask(), you=self.subject_side
        )
        if out is not None:
            # How often the tracker had to re-settle which partner is which,
            # and how often it could not: after an unresolved crossing every
            # per-player fact on that side rests on continuity alone.
            out["identity"] = getattr(self.project.tracking, "identity", None)
        return out

    def match(self) -> MatchChain | None:
        """The rally chain, or ``None`` without a court and a player on each side."""
        if self._match is not None:
            return self._match
        rallies = self.rallies()
        players = self.side_players()
        if rallies is None or not players or len({p.side for p in players}) < 2:
            return None
        review = self.project.match_review
        start = self.pose_start
        confirmations = [
            Confirmation(c.frame - start, c.field, c.value) for c in review.confirmations
        ]
        score_start = None if review.score_start is None else tuple(review.score_start[:2])
        self._match = build_chain(
            rallies, players, self.info.fps, confirmations, score_start=score_start
        )
        # How many peaks the geometry threw out before the chain ever saw
        # them, so the panel can say why there are fewer contacts than peaks.
        subject, others = self.chain_strokes()
        self._match.contacts_rejected = sum(x.rejected for x in [subject, *others] if x is not None)
        return self._match

    def match_summary(self) -> dict | None:
        """JSON-friendly rally chain, or ``None`` when there is no chain to run."""
        m = self.match()
        return None if m is None else m.summary()

    def edit_contact(self, frame: int, side: str, action: str) -> None:
        """Record that the user added, removed or confirmed a contact at ``frame``.

        ``frame`` is absolute, like an event's. The edit is applied the next
        time the chain's contacts are built, after detection and recovery.
        """
        if side not in SIDES:
            raise ValueError(f"no such side {side!r}")
        if action not in ("add", "remove", "confirm"):
            raise ValueError(f"cannot {action!r} a contact")
        with self.lock:
            self.project.match_review.contact_edits.append(
                ContactEdit(frame=int(frame), side=side, action=action)  # type: ignore[arg-type]
            )
            self._chain_strokes = None
            self._match = None

    def dismiss_issue(self, kind: str, frame: int, side: str | None) -> None:
        """Leave a question: it stays raised in the chain and leaves the queue."""
        with self.lock:
            self.project.match_review.dismissed.append(
                IssueDismissal(kind=str(kind), frame=int(frame), side=side)
            )

    def record_seam_verdict(
        self, before: int, after: int, verdict: str, side: str | None = None
    ) -> None:
        """Record what the user saw at one turn in the shuttle track.

        The verdict is kept whichever way it went, which is the whole point of
        having it: a seam marked "not a contact" is the only record that says
        somebody looked and found nothing, and without those a count of
        contacts found is not a rate of contacts found. One verdict per seam --
        answering it again replaces the earlier one.
        """
        if verdict not in ("contact", "turn"):
            raise ValueError(f"no such seam verdict {verdict!r}")
        if verdict == "contact" and side not in SIDES:
            raise ValueError("a seam judged a contact needs the side that hit")
        with self.lock:
            kept = [
                v
                for v in self.project.match_review.seam_verdicts
                if (int(v.before), int(v.after)) != (int(before), int(after))
            ]
            kept.append(
                SeamVerdict(
                    before=int(before),
                    after=int(after),
                    verdict=verdict,  # type: ignore[arg-type]
                    side=side,  # type: ignore[arg-type]
                )
            )
            self.project.match_review.seam_verdicts = kept

    def answer_review(
        self,
        action: str,
        frame: int,
        side: str | None,
        kind: str | None = None,
        value: str | None = None,
        seam: list[int] | None = None,
    ) -> None:
        """Record one answer from the queue or the tagger as the fact it settles.

        Every answer is one step for :meth:`undo_review`, including a move,
        which records two contact edits. Raises ``ValueError`` for an action
        the queue does not offer, or an answer missing the side or value it
        needs.

        A ``seam`` span makes the answer two records rather than one: the
        verdict, which says what a person saw at that turn, and -- when they
        saw a hit -- the contact edit that tells the chain about it. Both, and
        in that order, because they answer different questions and only the
        first can ever measure the detector.
        """
        if action == ACTION_UNDO:
            self.undo_review()
            return
        self._review_undo.append(
            (self.project.match_review.model_copy(deep=True), self.project.racket_hand)
        )
        del self._review_undo[:-MAX_REVIEW_UNDO]
        if action == ACTION_SEAM_NOT_CONTACT:
            if not seam or len(seam) < 2:
                raise ValueError("a seam answer needs the span it is about")
            self.record_seam_verdict(seam[0], seam[1], "turn")
            return
        if seam and len(seam) >= 2 and action == ACTION_ADD_CONTACT:
            self.record_seam_verdict(seam[0], seam[1], "contact", side)
        if action == ACTION_MOVE_CONTACT:
            if side is None or value is None:
                raise ValueError("moving a contact needs a side and the frame it moves to")
            self.edit_contact(frame, side, "remove")
            self.edit_contact(int(value), side, "add")
            return
        if action == ACTION_LABEL_SHOT:
            if side is None or value is None:
                raise ValueError("a shot label needs a side and a shot")
            self.label_shot(frame, side, value)
            return
        if action == ACTION_SET_RACKET_HAND:
            if side is None or value is None:
                raise ValueError("a racket hand needs a side and the hand")
            self.set_racket_hand(side, value)
            return
        contact_actions = {
            ACTION_CONFIRM_CONTACT: "confirm",
            ACTION_REMOVE_CONTACT: "remove",
            ACTION_ADD_CONTACT: "add",
        }
        if action in contact_actions:
            if side is None:
                raise ValueError("a contact answer needs a side")
            self.edit_contact(frame, side, contact_actions[action])
        elif action == ACTION_CONFIRM_WINNER:
            self.confirm_rally(frame, "winner", side)
        elif action == ACTION_CONFIRM_SERVER:
            self.confirm_rally(frame, "server", side)
        elif action == ACTION_DISMISS:
            if not kind:
                raise ValueError("leaving a question needs its kind")
            self.dismiss_issue(kind, frame, side)
        else:
            raise ValueError(f"the queue has no answer {action!r}")

    def undo_review(self) -> None:
        """Take back the last answer given in this session, whatever it changed.

        Raises ``ValueError`` when there is nothing to take back.
        """
        if not self._review_undo:
            raise ValueError("nothing to undo")
        with self.lock:
            self.project.match_review, self.project.racket_hand = self._review_undo.pop()  # type: ignore[assignment]
            self._invalidate_derived()

    def review_queue(self) -> dict:
        """The open questions, one at a time, with the answers each admits.

        Frames are absolute here, like everywhere the UI touches, and an
        option whose frame is ``None`` means "the frame the user is on".
        """
        review = self.project.match_review
        answered = (
            len(review.contact_edits)
            + len(review.confirmations)
            + len(review.dismissed)
            + len(review.racket_hands)
            + len(review.seam_verdicts)
            + (1 if review.score_start is not None else 0)
        )
        can_undo = bool(self._review_undo)
        m = self.match()
        if m is None:
            # A seam is a measurement of the video, not of the chain, so it is
            # askable on a clip that has no chain to raise questions of its own.
            seams = self._seam_items()
            return {
                "open": seams,
                "n_open": len(seams),
                "answered": answered,
                "can_undo": can_undo,
            }
        start = self.pose_start
        dismissed = [(d.kind, int(d.frame) - start, d.side) for d in review.dismissed]
        items = review_items(m, self.info.fps, dismissed)
        for item in items:
            item["frame"] = int(item["frame"]) + start
            for opt in item["options"]:
                if opt.get("frame") is not None:
                    opt["frame"] = int(opt["frame"]) + start
        # Order follows what an answer costs the answers already given. The
        # racket hand comes first because every contact on that side was
        # detected from the arm it names, so answering it later re-detects the
        # contacts underneath the answers already given. The shuttle's turns
        # come next for a weaker version of the same reason: answering one adds
        # or confirms a contact, which changes what the chain asks about
        # alternation, while no chain answer changes a turn. Both directions
        # were checked; this is the only order in which nothing is answered
        # twice.
        items = self._racket_hand_items(m) + self._seam_items() + items
        return {"open": items, "n_open": len(items), "answered": answered, "can_undo": can_undo}

    def _racket_hand_items(self, m: MatchChain) -> list[dict]:
        """One question per side whose racket hand nobody has stated yet.

        Asked once per side and only where that side has a contact to look
        at, with the video put on the first one so the answer is read off a
        swing rather than remembered. Left-handers are common enough in
        badminton that assuming otherwise is a real error and not a corner
        case: both players in the benchmark broadcast are left-handed, and so
        is the far player of ``lindan_rally``.
        """
        review = self.project.match_review
        dismissed = {(d.kind, d.side) for d in review.dismissed if d.kind == ISSUE_RACKET_HAND}
        first: dict[str, int] = {}
        for r in m.rallies:
            for c in r.contacts:
                if c.side is not None:
                    first.setdefault(c.side, int(c.frame))
        out: list[dict] = []
        for side in SIDES:
            if side not in first or side in review.racket_hands:
                continue
            if (ISSUE_RACKET_HAND, side) in dismissed:
                continue
            whose = "do you" if side == self.subject_side else f"does the player at the {side} end"
            out.append(
                {
                    "id": f"{ISSUE_RACKET_HAND}:{side}",
                    "kind": ISSUE_RACKET_HAND,
                    "rally": None,
                    "frame": first[side] + self.pose_start,
                    "side": side,
                    "question": f"Which hand {whose} hold the racket in?",
                    "detail": (
                        "Every contact on this side is found from the hitting arm, so the "
                        "wrong hand costs hits. It is asked and not measured: the two wrists "
                        "swing at the same speed to within a few per cent on the footage "
                        "here, which is no basis for a guess."
                    ),
                    "options": [
                        {
                            "action": ACTION_SET_RACKET_HAND,
                            "side": side,
                            "frame": first[side] + self.pose_start,
                            "value": hand,
                            "label": f"{hand.capitalize()}-handed",
                        }
                        for hand in ("right", "left")
                    ],
                }
            )
        return out

    def _seam_items(self) -> list[dict]:
        """One question per turn in the shuttle track nobody has judged yet.

        Asked before the chain's own questions and after the racket hands, for
        the reason given in :meth:`review_queue`: answering one of these adds or
        confirms a contact and so changes what the chain asks, while nothing the
        chain asks changes a turn.

        The question deliberately does not say what the pose detector thinks.
        On this footage the pose contacts are the thing under suspicion -- 693
        for 29 points -- so showing one next to the shuttle would be inviting
        the user to agree with the measurement being tested. What they are
        shown is the shuttle, and what they are asked is what they saw.
        """
        seams = self.shuttle_seams()
        if not seams:
            return []
        review = self.project.match_review
        judged = {(int(v.before), int(v.after)) for v in review.seam_verdicts}
        left = {(d.kind, int(d.frame)) for d in review.dismissed if d.kind == ISSUE_SHUTTLE_SEAM}
        fps = self.info.fps or 1.0
        out: list[dict] = []
        for seam in seams:
            if (seam.before, seam.after) in judged:
                continue
            if (ISSUE_SHUTTLE_SEAM, int(seam.frame)) in left:
                continue
            span = [int(seam.before), int(seam.after)]
            out.append(
                {
                    "id": f"{ISSUE_SHUTTLE_SEAM}:{seam.before}:{seam.after}",
                    "kind": ISSUE_SHUTTLE_SEAM,
                    "rally": None,
                    "frame": int(seam.frame),
                    "side": None,
                    "seam": span,
                    "question": (
                        f"The shuttle turned {seam.turn_deg:.0f} degrees at "
                        f"{seam.before / fps:.1f} s. Did a racket do it?"
                    ),
                    "detail": (
                        (
                            f"Seen turning between frames {seam.before} and {seam.after}. "
                            if seam.gap == 0
                            else f"Last seen at frame {seam.before}, next seen at {seam.after}. "
                        )
                        + "No free flight turns this far, but the top of a lift reverses "
                        "the same way from behind the baseline, so this cannot be told "
                        "apart without looking. Scrub to the hit before answering."
                    ),
                    "options": [
                        {
                            "action": ACTION_ADD_CONTACT,
                            "side": side,
                            "frame": None,
                            "seam": span,
                            "label": f"Yes, the {side} side hit, at the frame I am on",
                        }
                        for side in SIDES
                    ]
                    + [
                        {
                            "action": ACTION_SEAM_NOT_CONTACT,
                            "side": None,
                            "frame": int(seam.frame),
                            "seam": span,
                            "label": "No: it turned on its own, or that is not the shuttle",
                        }
                    ],
                }
            )
        return out

    def confirm_rally(self, frame: int, field: str, value: str | None) -> None:
        """Record what the user settled about the rally containing ``frame``.

        ``value`` of ``None`` withdraws an earlier answer. ``frame`` is an
        absolute frame index, like an event's. Raises ``ValueError`` for a
        field or value the chain cannot take.
        """
        allowed = CONFIRMABLE.get(field)
        if allowed is None or (value is not None and value not in allowed):
            raise ValueError(f"cannot confirm {field!r} as {value!r}")
        with self.lock:
            m = self.match()
            rel = int(frame) - self.pose_start
            hit = (
                None if m is None else next((r for r in m.rallies if r.start <= rel <= r.end), None)
            )
            # One answer per fact per rally: drop any earlier answer that
            # lands in the same rally, or at the same frame when no chain
            # exists to say which rally that is.
            keep = []
            for c in self.project.match_review.confirmations:
                same = c.field == field and (
                    (hit is not None and hit.start <= c.frame - self.pose_start <= hit.end)
                    or (hit is None and c.frame == int(frame))
                )
                if not same:
                    keep.append(c)
            if value is not None:
                keep.append(RallyConfirmation(frame=int(frame), field=field, value=value))  # type: ignore[arg-type]
            self.project.match_review.confirmations = keep
            self._match = None

    def set_score_start(self, score: tuple[int, int] | None) -> None:
        """Record the score ``(near, far)`` when the clip begins, or forget it."""
        with self.lock:
            if score is None:
                self.project.match_review.score_start = None
            else:
                near, far = int(score[0]), int(score[1])
                if near < 0 or far < 0:
                    raise ValueError("a score cannot be negative")
                self.project.match_review.score_start = [near, far]
            self._match = None

    def strokes(self) -> StrokeSeries | None:
        """Detected contacts with their descriptors, or ``None`` before tracking.

        Shot names are attached only where a shuttle launch was recovered for
        that contact; every other stroke keeps its descriptor and an empty
        ``shot``. Run :meth:`find_shuttle_launches` to populate them.
        """
        if self._strokes is not None:
            return self._strokes
        eff = self.effective_keypoints()
        if eff is None:
            return None
        calib = self.project.court
        camera = calib.camera if (calib is not None and calib.has_camera()) else None
        # The contact height in metres compares the racket's floor projection,
        # in the camera's frame, with the player's position, which for a
        # far-end player is kept in their own frame: half a turn away. Rather
        # than a height measured between two frames, a far subject gets none.
        far = self.subject_side == SIDE_FAR
        series = detect_strokes(
            eff[0],
            self.info.fps,
            self.racket(),
            self.racket_hand_for(self.subject_side),
            self.project.conf_threshold,
            track=self.court_track(),
            homography=None if far else self.homography(),
            camera=None if far else camera,
        )
        if self._launches:
            from mikiri.shots import name_shots

            cam_view = self.camera_view()
            name_shots(series, self._launches, view=None if cam_view is None else cam_view["view"])
        self._strokes = series
        return series

    def find_shuttle_launches(
        self,
        check_cancel: Callable[[], None] | None = None,
        progress: Callable[[float, str], None] | None = None,
    ) -> int:
        """Search for the shuttle in the frames just after each detected contact.

        Deliberately local rather than rally-long: tracking a shuttle across a
        whole clip on consumer footage is unreliable, but the frames right after
        a known contact are the easy case, and the launch direction and speed
        they yield are exactly what names a shot.

        Returns the number of contacts a launch was recovered for.
        """
        from mikiri.shuttle import background_plate, launch_after_hit

        series = self.strokes()
        racket = self.racket()
        eff = self.effective_keypoints()
        if series is None or racket is None or eff is None or not series.strokes:
            return 0
        start = self.pose_start
        bh = body_height_px(eff[0], self.project.conf_threshold)
        if not np.isfinite(bh) or bh <= 0:
            return 0
        calib = self.project.court
        camera = calib.camera if (calib is not None and calib.has_camera()) else None
        H = self.homography()

        boxes = self.player_boxes()
        found: dict[int, object] = {}
        with VideoReader(self.info.path, self.info) as reader:
            plate = background_plate(
                reader, self.project.trim_start, self.project.trim_end, colour=True
            )
            for k, stroke in enumerate(series.strokes):
                if check_cancel is not None:
                    check_cancel()
                if progress is not None:
                    progress(k / max(len(series.strokes), 1), f"Shuttle after contact {k + 1}")
                head = racket.head[stroke.frame]
                if not np.isfinite(head).all():
                    continue
                launch = launch_after_hit(
                    reader,
                    start + stroke.frame,
                    (float(head[0]), float(head[1])),
                    self.info.fps,
                    float(bh),
                    homography=H,
                    camera=camera,
                    plate=plate,
                    contact_height_m=stroke.contact_height_m,
                    player_boxes=boxes,
                )
                if launch is not None:
                    found[stroke.frame] = launch
        with self.lock:
            self._launches = found  # the setter drops the memoised strokes
        return len(found)

    def player_boxes(self) -> dict[int, list]:
        """Every tracked person's box, by absolute frame.

        The hitter's own body is the strongest distractor anywhere near the
        racket, and it is the one thing already known on every frame, so both
        shuttle searches cut it out of what they look at.
        """
        boxes: dict[int, list] = {}
        for meta in (self.project.frame_meta, *(o.frame_meta for o in self.project.others)):
            for m in meta or ():
                box = m.get("bbox")
                frame_no = m.get("frame")
                if box and frame_no is not None:
                    boxes.setdefault(int(frame_no), []).append(list(box))
        return boxes

    def play_stretches(self) -> list[tuple[int, int]]:
        """Stretches of play the shuttle is worth looking for in, absolute and inclusive.

        The clip's own segmentation where there is one, which on a calibrated
        broadcast means the wide shots and nothing else. That is not a saving
        to be traded against accuracy: at 0.4 s a frame it is the difference
        between a run and no run, and the frames it drops are close-ups,
        replays and adverts in which there is no shuttle to find. It also
        removes a quarter of what looked like evidence -- confining the track
        this way on the benchmark broadcast cut the turning seams from 71 to
        45 while losing none of the 25 that sit near a pose contact, because
        the rest was the tracker chasing a face.

        Intersected with the trim, which is the only lever the user has on a
        job measured in hours: a whole game is 40 minutes of tracking at this
        cost, and narrowing the in and out points is how somebody says which
        rally they actually want looked at. Every other consumer of the trim
        means the same thing by it.

        Falls back to the whole trimmed range when the clip was not segmented,
        which is the honest behaviour and an expensive one: an uncalibrated
        broadcast is kept whole on purpose (see :mod:`mikiri.segments`), so
        this is where that cost lands.
        """
        if self.project.tracking is None:
            return []
        whole = (
            max(int(self.project.tracking.start), int(self.project.trim_start)),
            min(int(self.project.tracking.end), int(self.project.trim_end)),
        )
        if whole[1] <= whole[0]:
            return []
        runs = getattr(self.project.tracking, "segments", None)
        if not runs:
            return [whole]
        out = []
        for run in runs:
            if run.get("state") != STATE_PLAY:
                continue
            lo, hi = max(whole[0], int(run["start"])), min(whole[1], int(run["end"]))
            if hi > lo:
                out.append((lo, hi))
        return out or [whole]

    def track_shuttle_over_play(
        self,
        check_cancel: Callable[[], None] | None = None,
        progress: Callable[[float, str], None] | None = None,
    ) -> int:
        """Track the shuttle across every stretch of play, and find its turns.

        The second and independent measurement of where the contacts are. The
        detector this app has run on until now reads a contact off the
        *player's* wrist, and on broadcast footage it over-triggers badly --
        693 contacts for 29 points on game one of the benchmark. A shuttle that
        reverses is the other half of the same event, measured on the other
        object, and the two disagreeing is exactly the information the wrist
        alone cannot supply.

        What this does not do is decide. The turns come back as questions
        (:data:`mikiri.match.ISSUE_SHUTTLE_SEAM`), because from behind the
        baseline the top of a lift reverses the shuttle as sharply as a racket
        does and nothing measured here separates the two. See
        :func:`mikiri.shuttle.turning_seams`.

        Returns the number of turns found for review.
        """
        from mikiri import tracknet
        from mikiri.shuttle import background_plate, track_shuttle, turning_seams

        stretches = self.play_stretches()
        if not stretches:
            return 0
        # The learned detector when its file is there, the classical one when
        # it is not. Measured side by side on the benchmark broadcast the
        # learned one sees the shuttle on far more frames and at a tenth of
        # the cost (see mikiri.tracknet), so it is the default and not an
        # option; the track it returns says which of the two spoke.
        model = tracknet.model_path(self.settings.resolved_models_dir())
        net = tracknet.TrackNet(model) if model.is_file() else None
        H = self.homography()
        boxes = self.player_boxes()
        total = sum(hi - lo + 1 for lo, hi in stretches)
        done = 0
        tracks: list[ShuttleTrack] = []
        with VideoReader(self.info.path, self.info) as reader:
            # One plate for the whole clip rather than one per stretch: the
            # camera does not move between rallies, and building it per stretch
            # would pay for a sample of frames again on every one of them. The
            # learned detector's is taken over the play only, because it is
            # shown the plate as a picture of the room and a median with the
            # cutaways in it is no room.
            if net is not None:
                plate = tracknet.background(reader, stretches)
            else:
                plate = background_plate(
                    reader, self.project.trim_start, self.project.trim_end, colour=True
                )
            for k, (lo, hi) in enumerate(stretches):
                span = hi - lo + 1
                base = done

                def report(share: float, base: int = base, span: int = span, k: int = k) -> None:
                    if progress is not None:
                        progress(
                            (base + share * span) / max(total, 1),
                            f"Shuttle through play {k + 1} of {len(stretches)}",
                        )

                if net is not None:
                    tracks.append(
                        net.track(
                            reader,
                            lo,
                            hi,
                            self.info.fps,
                            plate=plate,
                            check_cancel=check_cancel,
                            progress=report,
                        )
                    )
                else:
                    tracks.append(
                        track_shuttle(
                            reader,
                            lo,
                            hi,
                            self.info.fps,
                            homography=H,
                            player_boxes=boxes,
                            plate=plate,
                            check_cancel=check_cancel,
                            progress=report,
                        )
                    )
                done += span
        seams = [s for t in tracks for s in turning_seams(t)]
        with self.lock:
            self._shuttle_tracks = tracks
            self._seams = seams
        return len(seams)

    def shuttle_seams(self) -> list[Seam]:
        """The turns found by the last :meth:`track_shuttle_over_play`, or none."""
        return list(self._seams or [])

    def seams_summary(self) -> dict | None:
        """What the seam review has established, and what it has not.

        ``None`` only before the track has been run. Once it has, this reports
        even when it found nothing, and the difference matters: "not looked at"
        and "looked at, no turns" are opposite states, and collapsing them into
        an empty panel is the kind of silence this project treats as a bug
        rather than a withholding.

        The withholding here is the important part, and it is not the usual
        one. Every figure below is a count of *turns the shuttle track found*,
        and that is a different population from the contacts actually played:
        nothing here knows how many hits the track missed, because a missed hit
        leaves no turn to be counted. So this reports how many of the turns
        shown to a person were hits, and refuses the number everybody actually
        wants -- how often contact detection is right -- because measuring that
        needs the hits the track never saw, which needs the flights hand
        labelled and not merely the turns judged. Saying "13 of 38" without
        that caveat is exactly the mistake ``docs/shuttle.md`` records.
        """
        if self._shuttle_tracks is None:
            return None
        seams = self.shuttle_seams()
        verdicts = {
            (int(v.before), int(v.after)): v for v in self.project.match_review.seam_verdicts
        }
        judged = [verdicts[(s.before, s.after)] for s in seams if (s.before, s.after) in verdicts]
        contacts = [v for v in judged if v.verdict == "contact"]
        sources = sorted({t.source for t in self._shuttle_tracks})
        return {
            "n_seams": len(seams),
            # Which detector the track came from: the learned one and the
            # classical one fail differently, so the count is owed its source.
            "source": sources[0] if len(sources) == 1 else None,
            "n_judged": len(judged),
            "n_contacts": len(contacts),
            "n_turns": len(judged) - len(contacts),
            "by_side": {side: sum(1 for v in contacts if v.side == side) for side in SIDES},
            "complete": len(judged) == len(seams),
            "note": (
                # "Tracked and found nothing" is a result, and it is not the
                # same statement as "not tracked": the first says the shuttle's
                # path holds no turn sharp enough to be a hit, which on a clip
                # with rallies in it means the track failed rather than the
                # rallies did.
                "The shuttle was tracked across the play and its path holds no turn "
                "sharp enough to be a hit."
                if not seams
                else f"{len(judged)} of {len(seams)} turns judged"
                + (
                    f": {len(contacts)} were hits and {len(judged) - len(contacts)} were not."
                    if judged
                    else "."
                )
            ),
            "explain": (
                "A turn is the shuttle reversing further than free flight allows. These "
                "counts are over the turns the shuttle track found, not over the hits "
                "played: a hit the track never saw leaves no turn to judge, so nothing "
                "here says how often contact detection is right. That needs the flights "
                "labelled, not just these turns."
            ),
        }

    def shuttle_track_points(self) -> list[list[list[float]]]:
        """The rally-long track's flights, as ``[[frame, x, y], ...]`` each.

        Kept apart from :meth:`shuttle_points` in the payload although both
        draw the same way, because they are not equally believable and the
        overlay says so in its colours. A launch has been cropped and checked
        one by one; this path has not, and it is the thing the seam questions
        are asking the user to check. Detected frames only: a coasted position
        drawn as a sighting would be the app inventing the very evidence it is
        asking about.
        """
        out: list[list[list[float]]] = []
        for track in self._shuttle_tracks or ():
            flight: list[list[float]] = []
            for i, seen in enumerate(track.detected):
                p = track.xy[i]
                if seen and np.isfinite(p).all():
                    flight.append(
                        [int(track.start + i), round(float(p[0]), 1), round(float(p[1]), 1)]
                    )
                    continue
                if len(flight) >= 2:
                    out.append(flight)
                flight = []
            if len(flight) >= 2:
                out.append(flight)
        return out

    def racket(self) -> RacketSeries | None:
        """Racket-head estimate for the effective keypoints, or ``None``."""
        if self._racket is not None:
            return self._racket
        eff = self.effective_keypoints()
        if eff is None:
            return None
        self._racket = racket_series(
            eff[0],
            self.info.fps,
            self.racket_hand_for(self.subject_side),
            self.project.conf_threshold,
            self.px_per_cm(),
        )
        return self._racket

    @staticmethod
    def court_meta() -> dict:
        """Court dimensions and presets for the UI."""
        return {
            "length": COURT_LENGTH,
            "width": DOUBLES_WIDTH,
            "singles_width": SINGLES_WIDTH,
            "net_y": NET_Y,
            "short_service": SHORT_SERVICE_FROM_NET,
            "long_service": LONG_SERVICE_FROM_BASELINE,
            "presets": [
                {"id": pid, "label": p["label"], "hint": p["hint"], "n_points": len(p["points"])}
                for pid, p in PRESETS.items()
            ],
        }

    def px_per_cm(self) -> float | None:
        """Scale from the calibration, if any."""
        return self.project.calibration.px_per_cm

    def metrics(self) -> dict:
        """Flight time, hip rise and loading depth (px and cm when calibrated)."""
        ev = [e.model_dump() for e in self.project.events]
        fps = self.info.fps
        out: dict = {"flight_time_s": flight_time_s(ev, fps)}
        if out["flight_time_s"] is not None:
            t = out["flight_time_s"]
            out["flight_height_cm"] = round(100.0 * 9.81 * t * t / 8.0, 1)
        table = self.angles()
        scale = self.px_per_cm()
        if table is not None:
            frames = {e.name: e.frame - self.pose_start for e in self.project.events}
            hip = table.values["hip_y"]
            n = len(hip)
            to, la = frames.get("takeoff"), frames.get("landing")
            if to is not None and la is not None and 0 <= to < la < n:
                seg = hip[to : la + 1]
                if np.isfinite(hip[to]) and np.isfinite(seg).any():
                    rise = float(hip[to] - np.nanmin(seg))
                    out["hip_rise_px"] = round(rise, 1)
                    if scale:
                        out["hip_rise_cm"] = round(rise / scale, 1)
            dl = frames.get("deepest load")
            if dl is not None and 0 <= dl < n and np.isfinite(hip[dl]):
                lo = max(0, dl - int(round(1.5 * fps)))
                before = hip[lo:dl]
                before = before[np.isfinite(before)]
                if before.size:
                    depth = float(hip[dl] - np.percentile(before, 10))
                    out["load_depth_px"] = round(depth, 1)
                    if scale:
                        out["load_depth_cm"] = round(depth / scale, 1)
        return out

    # -- mutations -------------------------------------------------------

    def set_trim(self, start: int, end: int) -> None:
        """Set in/out frames (clamped and ordered)."""
        with self.lock:
            n = max(1, self.info.n_frames)
            start = int(min(max(start, 0), n - 1))
            end = int(min(max(end, 0), n - 1))
            if end < start:
                start, end = end, start
            self.project.trim_start = start
            self.project.trim_end = end
            self._invalidate_derived()

    def set_options(
        self,
        swap_lr: bool | None = None,
        camera_side: str | None = None,
        conf_threshold: float | None = None,
        name: str | None = None,
        notes: str | None = None,
        movement: str | None = None,
        racket_hand: str | None = None,
        lead_leg: str | None = None,
        coach_level: str | None = None,
        player: str | None = None,
    ) -> None:
        """Change display/analysis options."""
        from mikiri.coaching import LEVELS

        with self.lock:
            if coach_level in LEVELS:
                self.project.coach_level = coach_level  # type: ignore[assignment]
            if player is not None:
                self.project.player = player.strip()
            if swap_lr is not None:
                self.project.swap_lr = bool(swap_lr)
            if movement in PROFILES:
                self.project.movement = movement
            if racket_hand in ("right", "left"):
                self.project.racket_hand = racket_hand  # type: ignore[assignment]
                # The same fact in its other home, or the queue's older answer
                # would keep overriding what the user just chose here.
                if self.subject_side is not None:
                    self.project.match_review.racket_hands[self.subject_side] = racket_hand  # type: ignore[assignment]
            if lead_leg in ("auto", "left", "right"):
                self.project.lead_leg = lead_leg  # type: ignore[assignment]
            if camera_side in ("left", "right", "unknown"):
                self.project.camera_side = camera_side  # type: ignore[assignment]
            if conf_threshold is not None:
                self.project.conf_threshold = float(min(max(conf_threshold, 0.0), 1.0))
            if name is not None:
                self.project.name = name
            if notes is not None:
                self.project.notes = notes
            self._invalidate()

    def set_smoothing(self, smoothing: SmoothingSettings) -> None:
        """Replace smoothing settings."""
        with self.lock:
            self.project.smoothing = smoothing
            self._invalidate()

    def set_calibration(
        self,
        method: str,
        reference_cm: float | None = None,
        points: list[list[float]] | None = None,
        frame: int | None = None,
    ) -> Calibration:
        """Set the pixel scale from the athlete's height or two clicked points."""
        with self.lock:
            if method == "clear":
                self.project.calibration = Calibration()
                self._invalidate_derived()
                return self.project.calibration
            if method == "height":
                if not reference_cm or reference_cm <= 0:
                    raise ValueError("height_cm must be positive")
                eff = self.effective_keypoints()
                if eff is None:
                    raise ValueError("run tracking first")
                kp = eff[0]
                if frame is not None and 0 <= frame - self.pose_start < kp.shape[0]:
                    body_px = body_height_px(
                        kp[frame - self.pose_start], self.project.conf_threshold
                    )
                else:
                    body_px = body_height_px(kp, self.project.conf_threshold)
                if not np.isfinite(body_px) or body_px <= 0:
                    raise ValueError("could not measure the athlete's height in pixels")
                effective_cm = max(reference_cm - HEIGHT_TO_HEAD_ANKLE_CM, 1.0)
                self.project.calibration = Calibration(
                    px_per_cm=float(body_px / effective_cm),
                    method="height",
                    reference_cm=float(reference_cm),
                    frame=frame,
                    note=f"head-top to ankle = {body_px:.0f} px taken as stature minus {HEIGHT_TO_HEAD_ANKLE_CM} cm",
                )
                self._invalidate_derived()
                return self.project.calibration
            if method == "two_points":
                if not points or len(points) != 2 or not reference_cm or reference_cm <= 0:
                    raise ValueError("two points and a positive distance are required")
                (x1, y1), (x2, y2) = points
                dist_px = float(np.hypot(x2 - x1, y2 - y1))
                if dist_px <= 0:
                    raise ValueError("points coincide")
                self.project.calibration = Calibration(
                    px_per_cm=dist_px / float(reference_cm),
                    method="two_points",
                    reference_cm=float(reference_cm),
                    points=[[float(x1), float(y1)], [float(x2), float(y2)]],
                    frame=frame,
                    note=f"{dist_px:.1f} px between the two points",
                )
                self._invalidate_derived()
                return self.project.calibration
            raise ValueError(f"unknown calibration method {method!r}")

    # events

    def add_event(
        self, name: str, frame: int, source: str = "user", confidence: float | None = None
    ) -> EventMarker:
        """Add or move an event (names are unique per project)."""
        name = name.strip()
        if not name:
            raise ValueError("event name is empty")
        with self.lock:
            self._snapshot()
            frame = int(min(max(frame, 0), max(self.info.n_frames - 1, 0)))
            self.project.events = [e for e in self.project.events if e.name != name]
            ev = EventMarker(name=name, frame=frame, source=source, confidence=confidence)  # type: ignore[arg-type]
            self.project.events.append(ev)
            self.project.events.sort(key=lambda e: e.frame)
            self._invalidate_derived()
            return ev

    def update_event(
        self, index: int, name: str | None = None, frame: int | None = None
    ) -> EventMarker:
        """Rename or move an event by index."""
        with self.lock:
            if not 0 <= index < len(self.project.events):
                raise IndexError(index)
            self._snapshot()
            ev = self.project.events[index]
            if name is not None and name.strip():
                ev.name = name.strip()
            if frame is not None:
                ev.frame = int(min(max(frame, 0), max(self.info.n_frames - 1, 0)))
                ev.source = "user"
            self.project.events.sort(key=lambda e: e.frame)
            self._invalidate_derived()
            return ev

    def delete_event(self, index: int) -> None:
        """Remove an event by index."""
        with self.lock:
            if not 0 <= index < len(self.project.events):
                raise IndexError(index)
            self._snapshot()
            self.project.events.pop(index)
            self._invalidate_derived()

    def accept_suggestions(self, suggestions: list[dict]) -> list[EventMarker]:
        """Add automatic suggestions as events (source ``auto``)."""
        with self.lock:
            self._snapshot()
            added = []
            for s in suggestions:
                name = str(s.get("name", "")).strip()
                if not name:
                    continue
                frame = int(s.get("frame", 0))
                self.project.events = [e for e in self.project.events if e.name != name]
                ev = EventMarker(
                    name=name, frame=frame, source="auto", confidence=s.get("confidence")
                )
                self.project.events.append(ev)
                added.append(ev)
            self.project.events.sort(key=lambda e: e.frame)
            self._invalidate_derived()
            return added

    # corrections

    def set_correction(
        self, frame: int, joint: int, x: float, y: float, interpolated: bool = False
    ) -> None:
        """Place a keypoint by hand (display joint index, display pixels)."""
        if not 0 <= joint < len(KEYPOINT_NAMES):
            raise ValueError("bad joint index")
        with self.lock:
            self._snapshot()
            self._set_correction_nosnap(frame, joint, x, y, interpolated)

    def _set_correction_nosnap(
        self, frame: int, joint: int, x: float, y: float, interpolated: bool
    ) -> None:
        self.project.corrections = [
            c for c in self.project.corrections if not (c.frame == frame and c.joint == joint)
        ]
        self.project.corrections.append(
            Correction(
                frame=int(frame),
                joint=int(joint),
                x=float(x),
                y=float(y),
                interpolated=interpolated,
            )
        )
        self._invalidate()

    def delete_correction(self, frame: int, joint: int) -> bool:
        """Remove one correction; returns whether something was removed."""
        with self.lock:
            before = len(self.project.corrections)
            self._snapshot()
            self.project.corrections = [
                c for c in self.project.corrections if not (c.frame == frame and c.joint == joint)
            ]
            self._invalidate()
            return len(self.project.corrections) != before

    def clear_corrections(self) -> None:
        """Remove every correction."""
        with self.lock:
            self._snapshot()
            self.project.corrections = []
            self._invalidate()

    def interpolate_corrections(self, joint: int, start: int, end: int) -> int:
        """Linearly interpolate ``joint`` between two frames; returns frames changed."""
        with self.lock:
            corrected = self.corrected_keypoints()
            if corrected is None:
                raise ValueError("run tracking first")
            kp, _ = corrected
            s = start - self.pose_start
            e = end - self.pose_start
            new = interpolate_joint(kp, joint, s, e)
            if not new:
                return 0
            self._snapshot()
            for (rel, j), (x, y) in new.items():
                self._set_correction_nosnap(rel + self.pose_start, j, x, y, interpolated=True)
            return len(new)

    # tracking

    def run_request(
        self, select_point: tuple[float, float] | None = None, players: int = 1
    ) -> RunRequest:
        """Build the request for the current trim and settings.

        When the court is calibrated the request carries its outline, so
        tracking ignores people who are not standing on it -- on match footage
        that is the difference between following the player and following a
        line judge -- and its homography, so each tracker holds to its side of
        the net. ``players`` of two also tracks whoever stands on the other
        side, and raises ``ValueError`` without a court, because the other
        player is identified by side and by nothing else.
        """
        H = self.homography()
        if players not in (1, 2, 4):
            raise ValueError("players must be 1, 2 (singles) or 4 (doubles)")
        if players > 1 and H is None:
            raise ValueError(
                "calibrate the court before tracking both players: the other player is "
                "told apart by which side of the net they stand on"
            )
        return RunRequest(
            start=self.project.trim_start,
            end=self.project.trim_end,
            select_point=select_point,
            downscale_longest=self.settings.downscale_longest,
            det_every=self.settings.det_every,
            conf_threshold=self.settings.conf_threshold,
            court_polygon=self.court_polygon(),
            segment=self.settings.segment_clip,
            homography=None if H is None else [[float(v) for v in row] for row in H],
            players=max(1, int(players)),
        )

    def court_polygon(self, margin_m: float = 1.0) -> list[list[float]] | None:
        """The court outline in image pixels, or ``None`` without a calibration.

        Grown by ``margin_m`` on every side so a player who lunges over a
        sideline or chases a shot behind the baseline is still on it.
        """
        H = self.homography()
        if H is None:
            return None
        corners = np.array(
            [
                [-margin_m, -margin_m],
                [DOUBLES_WIDTH + margin_m, -margin_m],
                [DOUBLES_WIDTH + margin_m, COURT_LENGTH + margin_m],
                [-margin_m, COURT_LENGTH + margin_m],
            ]
        )
        px = court_to_image(H, corners)
        if not np.isfinite(px).all():
            return None
        return [[float(x), float(y)] for x, y in px]

    def apply_result(self, result: TrackingResult, request: RunRequest | None = None) -> None:
        """Store a tracking result in the project."""
        with self.lock:
            req = request or RunRequest(
                **result.extra.get("request", {"start": result.start, "end": result.end})
            )
            self.project.set_keypoints(result.keypoints)
            self.project.frame_meta = [m.to_dict() for m in result.meta]
            self.project.others = [
                TrackedPlayer(
                    side=o.side,
                    keypoints=np.round(np.asarray(o.keypoints, dtype=float), 2).tolist(),
                    frame_meta=[m.to_dict() for m in o.meta],
                )
                for o in result.others
            ]
            self.project.tracking = TrackingRun(
                backend=result.backend,
                model=result.model,
                downscale_longest=req.downscale_longest,
                det_every=req.det_every,
                conf_threshold=req.conf_threshold,
                start=result.start,
                end=result.end,
                select_point=None
                if req.select_point is None
                else [float(v) for v in req.select_point],
                seconds=result.seconds,
                cache_file=result.cache_file,
                side=result.side,
                players=1 + len(result.others),
                segments=(result.extra.get("segments") or {}).get("runs") or None,
                cuts=(result.extra.get("segments") or {}).get("cuts") or None,
                identity=result.extra.get("identity") or None,
            )
            self.project.conf_threshold = req.conf_threshold
            self._raw = result.keypoints.astype(np.float32)
            self._invalidate()

    # -- serialisation ---------------------------------------------------

    def state(self) -> dict:
        """Light-weight JSON view for the UI (no keypoints)."""
        p = self.project
        w, h = self.frame_size()
        return {
            "id": p.id,
            "name": p.name,
            "video": self.info.to_dict(),
            "frame_size": {"width": w, "height": h, "longest": self.settings.frame_cache_longest},
            "trim_start": p.trim_start,
            "trim_end": p.trim_end,
            "swap_lr": p.swap_lr,
            "camera_side": p.camera_side,
            "conf_threshold": p.conf_threshold,
            "smoothing": p.smoothing.model_dump(),
            "events": [e.model_dump() for e in p.events],
            "corrections": [c.model_dump() for c in p.corrections],
            "calibration": p.calibration.model_dump(),
            "tracking": None if p.tracking is None else p.tracking.model_dump(),
            "has_pose": self.raw_keypoints() is not None,
            "can_undo": bool(self._undo),
            "can_redo": bool(self._redo),
            "project_path": p.project_path,
            "notes": p.notes,
            "metrics": self.metrics() if self.raw_keypoints() is not None else {},
            "movement": p.movement,
            "racket_hand": p.racket_hand,
            "lead_leg": p.lead_leg,
            "assessment": self.assessment() if self.raw_keypoints() is not None else None,
            "court": None if p.court is None else p.court.model_dump(),
            "court_uncertainty": self.court_uncertainty(),
            "camera_view": self.camera_view(),
            "court_camera_error": self.court_camera_error,
            "footwork": (track.metrics if (track := self.court_track()) is not None else None),
            "players": self.players_summary(),
            "strokes": (stroke_summary(sv) if (sv := self.strokes()) is not None else None),
            "bouts": self.bouts_summary(),
            "match": self.match_summary(),
            "review": self.review_queue(),
            "seams": self.seams_summary(),
            "tagging": self.tagging(),
            "tactics": self.tactics(),
            "doubles": self.doubles(),
            "trends": self.trends(),
            "player": p.player,
            "split_steps": self.footwork_summary(),
            "coaching": self.coaching(),
            "coach_level": p.coach_level,
            "last_export": self.last_export,
            "meta": {
                "preset_events": preset_events(self.profile),
                "court": self.court_meta(),
                "movements": [
                    {
                        "id": prof.id,
                        "name": prof.name,
                        "description": prof.description,
                        "events": list(prof.events),
                        "detector": prof.detector,
                    }
                    for prof in PROFILES.values()
                ],
                "keypoint_names": list(KEYPOINT_NAMES),
                "skeleton_edges": [list(e) for e in SKELETON_EDGES],
                "angle_names": list(ANGLE_NAMES),
                "segment_names": list(SEGMENT_NAMES),
                "position_names": list(POSITION_NAMES),
                "hip_index": KP["hip"],
            },
        }

    def shuttle_points(self) -> list[list[list[float]]]:
        """Where the shuttle was seen, one flight at a time.

        Each entry is one recovered launch as ``[[frame, x, y], ...]`` in
        display pixels, in frame order. Grouped by flight rather than flattened
        because the overlay draws a line through the sightings, and a line
        through two different flights is a path the shuttle never took -- one
        player's hit joined to the other's. Within a flight the frames may skip
        where the search saw nothing, and the overlay leaves those gaps open
        for the same reason.

        Empty until :meth:`find_shuttle_launches` has run; there is nothing to
        draw before that, and saying so is the panel's job.
        """
        launches = self._launches or {}
        start = self.pose_start
        out: list[list[list[float]]] = []
        for hit in sorted(launches):
            launch = launches[hit]
            flight = [
                [int(hit) + int(offset) + start, round(float(x), 1), round(float(y), 1)]
                for (x, y), offset in zip(launch.points, launch.offsets)
                if np.isfinite([x, y]).all()
            ]
            if len(flight) >= 2:
                out.append(flight)
        return out

    def pose_payload(self) -> dict:
        """Heavy payload: keypoints, angles, diagnostics and suggestions."""
        eff = self.effective_keypoints()
        table = self.angles()
        if eff is None or table is None or self.project.tracking is None:
            return {"has_pose": False}
        kp, mask = eff
        start = self.project.tracking.start
        corrected = [np.flatnonzero(row).tolist() for row in mask]
        return {
            "has_pose": True,
            "start": start,
            "end": self.project.tracking.end,
            "fps": self.info.fps,
            "keypoints": np.round(kp, 1).tolist(),
            "corrected": corrected,
            "angles": table.to_lists(),
            "confidence": {
                name: np.round(table.confidence[name], 2).tolist() for name in ANGLE_NAMES
            },
            "meta": self.project.frame_meta or [],
            "suggestions": [s.to_dict() for s in self.suggestions()],
            "shuttle": self.shuttle_points(),
            "shuttle_track": self.shuttle_track_points(),
            "metrics": self.metrics(),
            "assessment": self.assessment(),
            # Which end the subject defends. Positions below are in the
            # camera's frame for the shared map; the footwork figures are in
            # the subject's own frame, which differs by a half turn when far.
            "side": self.subject_side,
            "positions": self._camera_frame(
                (track := self.court_track()), self.subject_side == SIDE_FAR
            ),
            "others": [
                {
                    "side": o.side,
                    "keypoints": np.round(o.keypoints, 1).tolist(),
                    "meta": o.meta,
                    "positions": self._camera_frame(ot, o.side == SIDE_FAR),
                    "footwork": None if ot is None else ot.metrics,
                }
                for o, ot in zip(self.others(), self.other_tracks())
            ],
            "speed": None
            if track is None
            else [None if not np.isfinite(v) else round(float(v), 2) for v in track.speed],
            "airborne": None if track is None else track.airborne.tolist(),
            "footwork": None if track is None else track.metrics,
            # 1-sigma position error per frame, so the UI can show the track's
            # own confidence rather than a single clip-wide figure.
            "position_sigma": None
            if track is None or track.cov is None
            else [
                None if not np.isfinite(a) else [round(float(a), 3), round(float(b), 3)]
                for a, b in zip(*_ellipse_axes(track.cov))
            ],
            "foot_height_m": None
            if track is None or track.height_m is None
            else [None if not np.isfinite(v) else round(float(v), 3) for v in track.height_m],
            "racket": None if (racket := self.racket()) is None else racket.to_dict(),
            "strokes": None if (sv := self.strokes()) is None else sv.to_dict(),
        }

    def save(self, path: str | Path | None = None) -> Path:
        """Write the project file, and keep the session for comparison if it was tracked."""
        with self.lock:
            out = self.project.save(path)
        record = self.session_record()
        if record is not None:
            self._history = remember(record)
        return out

    # -- over time ---------------------------------------------------------

    def session_record(self) -> dict | None:
        """This session as the history keeps it, or ``None`` before tracking.

        The summaries and nothing heavier: what the tactics and the coaching
        comparator read, plus enough to name the clip in a list.
        """
        if self.raw_keypoints() is None:
            return None
        p = self.project
        track = self.court_track()
        coaching = None
        if track is not None and track.metrics:
            strokes = self.strokes()
            stroke_sum = stroke_summary(strokes) if strokes is not None else None
            bouts = self.bouts_summary()
            advice = coach_advice(track.metrics, stroke_sum, level=p.coach_level, bouts=bouts)
            coaching = session_summary(advice, track.metrics, stroke_sum, bouts=bouts)
        tactics = self.tactics()
        return {
            "version": RECORD_VERSION,
            "project_id": p.id,
            "clip_key": clip_key(p.video.path, p.trim_start, p.trim_end),
            "project_path": p.project_path,
            "name": p.name,
            "video": Path(p.video.path).name,
            "player": p.player,
            "you": self.subject_side,
            "recorded_at": recorded_at(p.video.path, p.created_at),
            "saved_at": now_iso(),
            "duration_s": round(self.info.n_frames / self.info.fps, 1) if self.info.fps else None,
            "n_rallies": int(tactics.get("n_rallies", 0)),
            "tactics": tactics,
            "coaching": coaching,
        }

    def invalidate_trends(self) -> None:
        """Forget the cached history, after the store changed underneath."""
        self._history = None

    def trends(self) -> dict:
        """This session against the same player's kept ones, oldest first."""
        current = self.session_record()
        if current is None:
            return trends([])
        if self._history is None:
            self._history = load_history()
        kept = sessions_for(self._history, self.project.player)
        return trends(merge_current(kept, current))

    # -- export ----------------------------------------------------------

    def export(self, options: ExportOptions, job: Job | None = None) -> dict:
        """Write an export pack; returns the result dict (also kept as ``last_export``)."""
        eff = self.effective_keypoints()
        table = self.angles()
        if eff is None or table is None:
            raise ValueError("run tracking before exporting")
        kp, mask = eff
        out_dir = (
            Path(options.out_dir)
            if options.out_dir
            else exports_dir() / f"{self.project.name or 'clip'}_{self.project.id}"
        )
        inputs = ExportInputs(
            project=self.project,
            info=self.info,
            keypoints=kp,
            corrected=mask,
            angles=table,
            reader=self.reader,
            frame_cache=self.frame_cache,
            meta=self.project.frame_meta or [],
            metrics=self.metrics(),
            px_per_cm=self.px_per_cm(),
            assessment=self.assessment(),
            track=self.court_track(),
            racket=self.racket(),
            strokes=self.strokes(),
            coaching=self.coaching(limit=0),
            bouts=self.bouts_summary(),
            split_steps=self.footwork_summary(),
            match=self.match_summary(),
            tactics=self.tactics(),
            doubles=self.doubles(),
            trends=self.trends(),
        )

        def progress(frac: float, msg: str) -> None:
            if job is not None:
                job.set_progress(frac, msg)

        def check_cancel() -> None:
            if job is not None:
                job.check_cancel()

        result = export_pack(inputs, out_dir, options, progress=progress, check_cancel=check_cancel)
        self.last_export = result
        return result
