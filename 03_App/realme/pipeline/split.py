"""
Cutting a finished lecture into parts, at slide boundaries.

A lecture is rendered as one file. Splitting it into sections in a video
editor is fiddly, because "start part two where slide twenty-one appears" is
not visible in the waveform.

Every render writes `<name>_segments.json` beside the video. Slide times
follow the narration clock. Sparse stream copies can start at a nearby
keyframe, so measure the output clock before writing their sidecars.

COPY WHERE IT IS EXACT, RE-ENCODE WHERE IT IS NOT.

`-c copy` can only cut at a keyframe. Cutting a general video that way
silently moves the boundary back to wherever the last keyframe happened to be,
so the part gains the tail of the previous section.

But a RealMe master is assembled by `compose.concat`, which is a `-c copy`
concat of one mp4 per slide, so every slide boundary in it IS a keyframe. At
exactly the points this tool cuts, a stream copy is exact, lossless, and
roughly two orders of magnitude faster than re-encoding a forty-minute
lecture.

So the default is `auto`: copy, measure where it actually landed, and re-encode
only that part if the boundary moved. A video that has been through another
editor, or re-encoded elsewhere, falls back automatically and says so. Neither
speed nor precision is assumed -- the fast path is taken and then checked.

MEASURED AFTERWARDS, ALWAYS. ffmpeg is asked for a span and reports success;
what lands on disk is checked with ffprobe against what was planned. A cut that
came out 0.4s off is reported, not assumed away.
"""
from __future__ import annotations
import json, re
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass, field, asdict
from fractions import Fraction
from pathlib import Path

from realme.core.textio import read_text
from realme.core.media import duration_from_probe, probe

#: How far a finished part may sit from its planned length before it is
#: called out, in seconds. Re-encoding lands within a frame or two; a third of
#: a second means something moved that should not have.
#:
#: This does NOT decide whether a stream copy landed correctly. Asked for a
#: start and a duration, ffmpeg snaps the start back to the previous keyframe
#: and still honours the duration -- so a copy that begins in the wrong slide
#: comes out exactly the right length. Where a copy may be used is settled by
#: `keyframe_times` before cutting, not inferred from the result afterwards.
DRIFT_TOLERANCE_S = 0.35

#: How far from a cut point a keyframe may sit and still be used, in seconds:
#: (earliest, latest) relative to the requested time.
#:
#: Asymmetric on purpose. A keyframe slightly LATE costs a few milliseconds
#: off the front of the slide's own lead-in pause, which is invisible. A
#: keyframe slightly EARLY shows a flash of the PREVIOUS slide. So late is
#: cheap and early is nearly forbidden.
#:
#: The late figure is not arbitrary: a master concatenated by `compose.concat`
#: carries a constant ~23 ms offset from the audio encoder's priming delay, so
#: its slide boundaries land just after the times the sidecar records. Without
#: room for that, every part in a real lecture would fall back to re-encoding.
KEYFRAME_WINDOW_S = (-0.05, 0.20)

#: How the parts are cut.
#:   auto    copy, measure, re-encode only what the copy got wrong (default)
#:   copy    stream copy always: instant and lossless, wrong off a keyframe
#:   encode  re-encode always: exact anywhere, slow, one generation of loss
MODES = ("auto", "copy", "encode")

#: Characters Windows will not accept in a file name, plus the ones that make
#: a shell line ambiguous. Replaced rather than rejected: "Bias: what to do"
#: is a valid title but not a valid file name.
_UNSAFE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


@dataclass
class Part:
    """One output file: a run of consecutive slides."""
    index: int                    # 1-based, in output order
    title: str
    first_slide: int
    last_slide: int
    start_s: float
    end_s: float
    filename: str = ""
    #: Filled in after cutting, by measurement.
    how: str = ""                 # "copy" or "encode": what actually happened
    measured_s: float | None = None
    drift_s: float | None = None
    captions: str = ""
    cut_list: str = ""
    note: str = ""
    # Sparse copy records the source time at output zero alongside the request.
    source_zero_s: float | None = None
    keyframe_s: float | None = None

    @property
    def planned_s(self) -> float:
        return self.end_s - self.start_s

    def as_dict(self) -> dict:
        d = asdict(self)
        d["planned_s"] = round(self.planned_s, 3)
        return d


@dataclass
class SplitPlan:
    parts: list[Part] = field(default_factory=list)
    total_s: float = 0.0
    slides: int = 0

    def summary(self) -> str:
        return (f"{len(self.parts)} part(s) from {self.slides} slides, "
                f"{self.total_s / 60:.1f} minutes total")

    def as_dict(self) -> dict:
        return {"parts": [p.as_dict() for p in self.parts],
                "total_s": round(self.total_s, 3), "slides": self.slides}


def safe_name(title: str, fallback: str) -> str:
    """A file name from a typed title, without losing the title's meaning."""
    cleaned = _UNSAFE.sub("-", (title or "").strip())
    cleaned = re.sub(r"\s+", "_", cleaned).strip("._-")
    # Windows also refuses a trailing dot and reserves a handful of names.
    if cleaned.upper().split(".")[0] in {
            "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4",
            "LPT1", "LPT2", "LPT3"}:
        cleaned = f"_{cleaned}"
    return cleaned[:80] or fallback


def load_cuts(segments_json: Path) -> tuple[list[dict], dict]:
    """The per-slide cut list, and the render settings beside it.

    Cut times come from the same sidecar `splice` reads, and its guard is
    reused so an unrelated JSON gets the same explanation from both.
    """
    from realme.pipeline.splice import read_segments
    segs, render = read_segments(Path(segments_json))       # validates
    raw = json.loads(read_text(segments_json))
    cuts = []
    for s, r in zip(segs, raw.get("segments", [])):
        cuts.append({**r, "slide": s.slide, "start_s": s.start_s, "end_s": s.end_s,
                     "words": r.get("words", 0),
                     "speech_start_s": r.get("speech_start_s", s.start_s)})
    return cuts, {**render, "total_s": float(raw.get("total_s") or 0.0),
                  "master": raw.get("master", "")}


def plan(cuts: list[dict], starts: list[int], titles=None,
         *, stem: str = "lecture", total_s: float | None = None) -> SplitPlan:
    """
    Turn "start a new part at slide 9 and slide 21" into spans.

    `starts` are slide numbers where a NEW part begins. Slide 1 is always the
    beginning of the first part whether or not it is listed, because a part
    that started at slide 9 and left slides 1-8 in no file at all would lose
    them silently.
    """
    if not cuts:
        raise ValueError("The cut list is empty; there is nothing to split.")
    by_slide = {c["slide"]: c for c in cuts}
    ordered = sorted(by_slide)
    first, last = ordered[0], ordered[-1]

    wanted = sorted({int(s) for s in (starts or [])} | {first})
    unknown = [s for s in wanted if s not in by_slide]
    if unknown:
        raise ValueError(
            f"This video has slides {first}-{last}; cannot start a part at "
            f"{', '.join(map(str, unknown))}.")

    titles = list(titles or [])
    p = SplitPlan(slides=len(ordered))
    for i, begin in enumerate(wanted):
        end_slide = (wanted[i + 1] - 1) if i + 1 < len(wanted) else last
        # The slide before the next split point may not exist if the deck
        # numbering has gaps; take the last one that does.
        end_slide = max([s for s in ordered if s <= end_slide] or [begin])
        title = titles[i].strip() if i < len(titles) and titles[i] else ""
        default = (f"slides{begin:02d}-{end_slide:02d}")
        # A part runs to where the next one starts, not merely to the end of
        # its last slide: a video inserted after that slide (an animation,
        # say) sits in between and belongs to this part. With nothing
        # inserted the two are the same number.
        if i + 1 < len(wanted):
            stop = by_slide[wanted[i + 1]]["start_s"]
        else:
            stop = max(by_slide[end_slide]["end_s"], total_s or 0.0)
        # And the first part starts where the VIDEO starts, not where its
        # first slide does: a video inserted before slide 1 plays before
        # that, and would otherwise be in no part at all.
        start = 0.0 if i == 0 else by_slide[begin]["start_s"]
        part = Part(index=i + 1, title=title or default,
                    first_slide=begin, last_slide=end_slide,
                    start_s=start, end_s=stop)
        part.filename = f"{stem}_{i + 1:02d}_{safe_name(title, default)}.mp4"
        p.parts.append(part)
    p.total_s = p.parts[-1].end_s - p.parts[0].start_s if p.parts else 0.0
    return p


def to_projects(video: Path, p: SplitPlan, outdir: Path, source_project: Path,
                projects_root: Path, *, log=print) -> list[dict]:
    """Make each part a project of its own: slides, notes, captions, a deck.

    The counterpart of what a join does. A part that is only a video and a
    caption file cannot be opened, corrected or re-recorded.

    Each part moves out of the parts folder into its own project directory,
    taking its captions and cut list with it, and is then assembled from the
    slides it covers. A part that cannot be assembled keeps its files and is
    reported; the others are unaffected.
    """
    import shutil
    from realme.pipeline.assemble import assemble, Source
    made = []
    # The record of the split belongs to the lecture that was split, not to a
    # folder that is about to disappear.
    leftover = Path(outdir) / "parts.json"
    if leftover.is_file():
        target = Path(source_project) / "_work" / f"{Path(video).stem}_parts.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(leftover), str(target))
    for part in p.parts:
        name = Path(part.filename).stem
        dest_dir = Path(projects_root) / name
        if dest_dir.exists() and any(dest_dir.iterdir()):
            log(f"  ! a project called '{name}' already exists; part "
                f"{part.index} was left in the parts folder")
            made.append({"part": part.index, "error": f"'{name}' already exists"})
            continue
        dest_dir.mkdir(parents=True, exist_ok=True)
        src = Path(outdir) / part.filename
        moved = dest_dir / part.filename
        shutil.move(str(src), str(moved))
        for extra in (".srt",):
            f = src.with_suffix(extra)
            if f.is_file():
                shutil.move(str(f), str(moved.with_suffix(extra)))
        cut = src.with_name(src.stem + "_segments.json")
        if cut.is_file():
            dest_cut = moved.with_name(moved.stem + "_segments.json")
            shutil.move(str(cut), str(dest_cut))
            # Renumber the cut list to this project's OWN slide numbers.
            #
            # A part keeps the original numbers while it is a fragment of its
            # parent -- that is how the assembly knows which slides it covers,
            # and it is what makes a rejoin restore the original numbering. But
            # the moment it becomes a project in its own right, its manifest
            # and its slide images are renumbered from 1, and a cut list still
            # saying "slides 3 and 4" would ask for pictures that do not
            # exist. The original number is kept as provenance, not as an
            # index.
            try:
                data = json.loads(read_text(dest_cut))
                for i, seg in enumerate(data.get("segments", [])):
                    seg["source_slide"] = seg.get("slide")
                    seg["slide"] = i + 1
                    seg["segment_id"] = i + 1
                data["project_id"] = name
                dest_cut.write_text(json.dumps(data, indent=2), encoding="utf-8")
            except (ValueError, OSError) as e:
                log(f"  ! could not renumber {dest_cut.name}: {e}")
        try:
            a = assemble([Source(video=moved, project=Path(source_project),
                                 slides=list(range(part.first_slide,
                                                   part.last_slide + 1)))],
                         dest_dir, name, title=part.title, log=log)
            made.append({"part": part.index, "project_id": a.project_id,
                         "slides": a.slides, "deck": a.deck})
        except ValueError as e:
            log(f"  ! part {part.index} is a video but not a lecture: {e}")
            made.append({"part": part.index, "error": str(e)})
    return made


# ------------------------------------------------------------------ captions

_SRT_TIME = re.compile(
    r"(\d{2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*"
    r"(\d{2}):(\d{2}):(\d{2})[,.](\d{1,3})")


def _secs(h, m, s, ms) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000.0


def _stamp(t: float) -> str:
    # One formatter for every SRT stamp: rounding the milliseconds on their
    # own would print ",1000" whenever they rounded up.
    from realme.pipeline.captions import _ts
    return _ts(t, ",")


def slice_srt(srt: Path, start_s: float, end_s: float, out: Path) -> Path | None:
    """The captions belonging to one part, rebased to start at zero.

    Sliced from the finished .srt rather than rebuilt from the manifest, on
    purpose: the video and its captions may outlive the project.

    A cue straddling a boundary is kept by the part that holds its START and
    clipped there, so a sentence spoken across the join appears once rather
    than twice or not at all.
    """
    srt = Path(srt)
    if not srt.is_file():
        return None
    blocks = re.split(r"\n\s*\n", srt.read_text(encoding="utf-8", errors="replace"))
    kept, n = [], 0
    for block in blocks:
        m = _SRT_TIME.search(block)
        if not m:
            continue
        a = _secs(*m.group(1, 2, 3, 4))
        b = _secs(*m.group(5, 6, 7, 8))
        if a < start_s or a >= end_s:
            continue
        text = block[m.end():].strip("\n")
        n += 1
        kept.append(f"{n}\n{_stamp(a - start_s)} --> "
                    f"{_stamp(min(b, end_s) - start_s)}\n{text}")
    if not kept:
        return None
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n\n".join(kept) + "\n", encoding="utf-8")
    return out


# ------------------------------------------------------------------- cutting

def keyframe_times(video: Path) -> list[float]:
    """Every keyframe in the video stream, in seconds.

    One ffprobe pass with `-skip_frame nokey`, which demuxes without decoding
    the frames in between, so it is quick even on a long lecture. Asking the
    file directly is the only reliable way to know where a stream copy can
    begin.
    """
    import subprocess
    from realme.core.media import require
    out = subprocess.run(
        [require("ffprobe"), "-v", "error", "-select_streams", "v",
         "-skip_frame", "nokey", "-show_entries", "frame=pts_time",
         "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    times = []
    for line in out.stdout.splitlines():
        token = line.strip().rstrip(",")
        if not token:
            continue
        try:
            times.append(float(token))
        except ValueError:
            continue
    return sorted(times)


def snap_to_keyframe(t: float, keys: Sequence[float]) -> float | None:
    """The keyframe a copy may start from for a cut at `t`, or None.

    Returns the keyframe itself rather than `t`, so the cut is made exactly
    where the copy would land anyway, rather than ffmpeg silently moving a
    time it cannot honour.
    """
    lo, hi = KEYFRAME_WINDOW_S
    # Both probes return sorted timestamps. Only the two neighbours can
    # win. Keep the original subtraction at the asymmetric window edges.
    i = bisect_left(keys, t)
    candidates = keys[max(0, i - 1):i + 1]
    return min((k for k in candidates if lo <= k - t <= hi),
               key=lambda k: abs(k - t), default=None)


def copy_cut(video: Path, start_s: float, duration_s: float, out: Path) -> Path:
    """One span, stream-copied: no re-encoding, no generation loss.

    `-t` rather than `-to`, because with `-ss` placed before `-i` the meaning
    of `-to` has changed between ffmpeg versions while a duration never has.
    `-avoid_negative_ts make_zero` is what makes the part start at 00:00
    instead of carrying the original timeline's timestamps into a file that
    some players then refuse to seek in.
    """
    from realme.core.media import require, run
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    run([require("ffmpeg"), "-y", "-loglevel", "error",
         "-ss", f"{start_s:.3f}", "-i", str(video), "-t", f"{duration_s:.3f}",
         "-c", "copy", "-avoid_negative_ts", "make_zero",
         "-movflags", "+faststart", str(out)],
        f"copy {start_s:.1f}s +{duration_s:.1f}s")
    return out


def _measure(part: Part, dest: Path, *, keyframe_s=None) -> float | None:
    """Measured length of what landed, or None when it cannot be read."""
    try:
        info = probe(dest)
        part.measured_s = round(duration_from_probe(info, dest), 3)
        part.keyframe_s = keyframe_s
        part.source_zero_s = None
        if keyframe_s is not None:
            # make_zero shifts both tracks. AAC can start before the first
            # picture (including the very first slide). Keep this offset.
            v = next(s for s in info["streams"] if s["codec_type"] == "video")
            first = int(v["start_pts"]) * Fraction(v["time_base"])
            part.source_zero_s = round(keyframe_s - float(first), 9)
        part.drift_s = round(part.measured_s - part.planned_s, 3)
        return part.drift_s
    except Exception as e:
        part.note = f"could not measure the finished file: {e}"
        return None


def execute(video: Path, p: SplitPlan, outdir: Path, *, srt: Path | None = None,
            mode: str = "auto", cuts: list[dict] | None = None,
            render: dict | None = None, log=print) -> SplitPlan:
    """Cut every part, then MEASURE what landed rather than trusting ffmpeg.

    `cuts` and `render` are the sidecar the plan was made from. Passing them
    lets each part carry its own cut list; without them the parts are still
    correct video, just no longer splittable themselves.
    """
    cuts = cuts or []
    render = render or {}
    from realme.pipeline.splice import cut
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}, not {mode!r}")
    video, outdir = Path(video), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    from realme.pipeline.sparse_seek import timeline
    index = timeline(video)
    keys = [] if mode == "encode" else (index.keys if index else keyframe_times(video))
    if mode != "encode":
        log(f"  {len(keys)} keyframe(s) in the source")
    for part in p.parts:
        dest = outdir / part.filename
        log(f"  part {part.index}: slides {part.first_slide}-{part.last_slide}, "
            f"{part.start_s:.1f}s to {part.end_s:.1f}s -> {dest.name}")
        snap = snap_to_keyframe(part.start_s, keys) if mode != "encode" else None
        if index and snap is not None:
            stop = (index.end if part is p.parts[-1] and abs(part.end_s-index.end) <= DRIFT_TOLERANCE_S
                    else snap_to_keyframe(part.end_s, keys))
            # Both edges must be safe. A copy ending inside a held
            # picture can otherwise extend well past the requested cut.
            if stop is None or stop <= snap:
                snap = None
        if snap is not None:
            if index:
                index.copy(video, snap, stop, dest)
            else:
                copy_cut(video, snap, part.end_s - snap, dest)
            part.how = "copy"
            drift = _measure(part, dest, keyframe_s=snap if index else None)
            if index and (drift is None or abs(drift) > DRIFT_TOLERANCE_S):
                raise ValueError(f"Unexpected duration copying sparse part {part.index}")
        elif mode == "copy":
            if index:
                raise ValueError("Sparse stream copy requires keyframes at both cuts. Use auto or encode.")
            # Asked for, so done -- and logged, because the boundary will be
            # wrong and nothing else would reveal it.
            copy_cut(video, part.start_s, part.planned_s, dest)
            part.how = "copy"
            drift = _measure(part, dest)
            part.note = ("no keyframe at this cut point, so the copy begins "
                         "in the previous slide; use auto or encode for an "
                         "exact boundary")
        else:
            if mode == "auto":
                log("    no keyframe at this cut point; re-encoding this part "
                    "so the boundary is exact")
            cut(video, part.start_s, part.end_s, dest, fps=render.get("fps"))
            part.how = "encode"
            drift = _measure(part, dest)
        if drift is not None and abs(drift) > DRIFT_TOLERANCE_S and not part.note:
            part.note = (f"came out {drift:+.2f}s from the "
                         f"{part.planned_s:.2f}s asked for")
        if part.note:
            log(f"    ! {part.note}")

    # The following part's measured zero is also this part's exclusive
    # boundary. Use one shared boundary so cues near a snap occur once.
    for i, part in enumerate(p.parts):
        dest = outdir / part.filename
        base, end = part.start_s, part.end_s
        if index:
            if part.source_zero_s is not None:
                base = part.source_zero_s
            following = p.parts[i+1] if i+1 < len(p.parts) else None
            if (following and following.start_s == part.end_s
                    and following.source_zero_s is not None):
                end = following.source_zero_s
            elif part.keyframe_s is not None and not following:
                end = base + part.measured_s
        if srt:
            sliced = slice_srt(Path(srt), base, end,
                               dest.with_suffix(".srt"))
            if sliced:
                part.captions = sliced.name
        # Each part gets its own cut list, rebased to its own zero. Without it
        # a part is just a video: it cannot be split again, and rejoining the
        # set produces a lecture with no slide times at all. The slide NUMBERS
        # are kept as they were in the whole deck, so a part covering slides
        # 4-6 still calls them 4, 5 and 6 rather than renaming them 1, 2, 3.
        part_cuts = [c for c in cuts
                     if part.first_slide <= c["slide"] <= part.last_slide]
        if part_cuts:
            part_render = {k: v for k, v in render.items() if k not in ("total_s", "master")}
            if index and part.how == "encode":
                part_render.update(fps=render.get("fps") or index.fps, slide_mode="classic")
                for key in ("sparse_crf", "sparse_keyframe_s"):
                    part_render.pop(key, None)
            def relative(t):
                if part.keyframe_s is not None:
                    t = min(end, max(base, t))
                return round(t - base, 3)

            def slide_time(t):
                if index and part.keyframe_s is not None:
                    # Preserve zero and the end of the exported part. Keep
                    # interior slide boundaries on actual video keys.
                    if t == part.start_s:
                        return 0.0
                    if t == part.end_s:
                        return relative(end)
                    key = snap_to_keyframe(t, keys)
                    if key is not None:
                        return relative(key)
                return relative(t)

            dest.with_name(dest.stem + "_segments.json").write_text(json.dumps({
                "version": 1, "project_id": dest.stem, "master": dest.name,
                "total_s": relative(end),
                "render": part_render,
                "part_of": Path(video).name,
                "segments": [{**c,
                              "start_s": slide_time(c["start_s"]),
                              "end_s": slide_time(c["end_s"]),
                              "speech_start_s": relative(c.get("speech_start_s", c["start_s"])),
                              "speech_end_s": relative(c.get("speech_end_s", c["end_s"]))}
                             for c in part_cuts],
            }, indent=2), encoding="utf-8")
            part.cut_list = dest.stem + "_segments.json"
    kinds = {x.how for x in p.parts}
    if kinds == {"copy"}:
        log("  every part was copied without re-encoding: no quality was lost")
    elif "encode" in kinds and "copy" in kinds:
        log(f"  {sum(1 for x in p.parts if x.how == 'encode')} of {len(p.parts)} "
            f"part(s) had to be re-encoded to land on the boundary")
    (outdir / "parts.json").write_text(json.dumps(p.as_dict(), indent=2),
                                       encoding="utf-8")
    return p
