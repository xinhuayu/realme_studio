"""
Lecture build, split into two phases.

Phase 1 (write_script) is cheap: one LLM call, no audio. Phase 2 (render) is
where the money and the minutes go. Keeping them separate means the instructor
reads and fixes the narration BEFORE anything is synthesized: the
human-in-the-loop review step, and the main cost control.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from realme.adapters.base import QuotaExceeded
from realme.core.ledger import RenderLedger
from realme.core.textio import read_text
from realme.core.media import MediaError, duration_of, probe
from realme.core.schema import Manifest
from realme.pipeline import slides as slides_mod, compose, captions
from realme.pipeline.speak import speak_segment, join_utterances
from realme.text.lexicon import Lexicon
from realme.pipeline import signalling as sig
from realme.pipeline import pdfdoc


def _noop(*_a, **_k):
    pass


# ---------------------------------------------------------------- phase 1

def write_script(deck: Path, outdir: Path, writer, *, style="", course_context="",
                 width=1920, seconds_per_slide: int | None = None,
                 log=_noop) -> tuple[Manifest, list[Path]]:
    """Rasterize the deck and draft narration. No audio is produced.

    `seconds_per_slide` is an argument, not a process-wide environment
    variable set by the caller, so one request's setting cannot carry over to
    the next draft. The environment remains the CLI's way in (`--seconds-per-
    slide` sets it before this is called) and the fallback here.
    """
    deck, outdir = Path(deck), Path(outdir)
    work = outdir / "_work"
    work.mkdir(parents=True, exist_ok=True)

    # Before the preflight, not after: a hosted writer's preflight is a
    # network call, and a mistyped deck path or the wrong working directory
    # should not cost that wait before it is reported.
    slides_mod.require_deck(deck)

    log("Preflight")
    if writer is not None:
        writer.preflight()

    log("Rasterizing deck")
    pdf = slides_mod.deck_to_pdf(deck, work)
    slide_pngs = slides_mod.rasterize(pdf, work / "slides", width_px=width)
    content = slides_mod.extract_content(deck, pdf)
    notes = [c.as_prompt() for c in content]
    with_notes = sum(1 for c in content if c.speaker_notes)
    log(f"{len(slide_pngs)} slides at {width}px"
        + (f", {with_notes} with speaker notes" if with_notes else ""))
    # Say so when a format that CAN carry notes carries none. The narration is
    # then drafted from the visible slide text alone, and tends to read like
    # the slides being recited.
    if Path(deck).suffix.lower() in {".pptx", ".ppt"} and not with_notes:
        log("  ! This deck has no speaker notes. Narration will come only from "
            "the text visible")
        log("    on each slide, which is what your audience can already read. "
            "Writing notes")
        log("    in PowerPoint's notes pane is the single biggest improvement "
            "available here.")

    if writer is None:
        # An imported or previously-approved script. Reuse it rather than
        # regenerating it.
        manifest = load_script(outdir)
        log(f"Using the existing script ({len(manifest.segments)} segments, "
            f"source={manifest.script_source})")
        if len(manifest.segments) != len(slide_pngs):
            log(f"  ! {len(manifest.segments)} script sections vs "
                f"{len(slide_pngs)} slides - they should match")
        return manifest, slide_pngs

    # What each slide should run to, measured from the slide. A global median
    # cannot tell a section divider from a dense table from a full-page figure.
    # A PDF that cannot be read is logged, and every slide then gets the
    # default band.
    pages = []
    try:
        pages = pdfdoc.read_pages(pdf)
    except Exception as e:
        log(f"  could not read the PDF for per-slide weighting "
            f"({type(e).__name__}: {e}); using the default band for every slide")
    if pages:
        marked = pdfdoc.mark_furniture(pages)
        if marked:
            log(f"  {marked} decorative mark(s) across the deck - logos and "
                f"template art; the model is told to pass over them")
    import os as _os
    from realme.adapters.script_writer import SECONDS_PER_SLIDE, WORDS_PER_MINUTE
    secs = int(seconds_per_slide
               or _os.environ.get("REALME_SECONDS_PER_SLIDE")
               or SECONDS_PER_SLIDE)
    targets = slide_targets(content, pages, seconds_per_slide=secs)
    furniture = [len(p.images) - len(p.content_images) for p in pages]
    kinds = {}
    for t in targets:
        kinds[t[3]] = kinds.get(t[3], 0) + 1
    if kinds:
        log("  slide weight: "
            + ", ".join(f"{n} {k}" for k, n in sorted(kinds.items())))

    log(f"Drafting narration via {writer.name}")
    # The writer's diagnostics go to this job's log, not to stderr.
    # Attribute rather than argument so a writer without one
    # (the placeholder) needs no change.
    writer.log = log
    import inspect
    takes_bands = "targets" in inspect.signature(writer.write_lecture).parameters
    if takes_bands:
        manifest = writer.write_lecture(slide_pngs, notes, style,
                                        course_context, targets=targets,
                                        furniture=furniture,
                                        seconds_per_slide=secs)
    else:
        # A writer without per-slide bands. Chosen by signature, not by
        # catching TypeError, which would also catch a TypeError raised
        # inside the call and repeat a paid request.
        manifest = writer.write_lecture(slide_pngs, notes, style, course_context)
    raw = getattr(writer, "last_response", None)
    if raw is not None:
        (work / "script_response.json").write_text(
            json.dumps(raw, indent=1), encoding="utf-8")
    if len(manifest.segments) != len(slide_pngs):
        raise RuntimeError(
            f"{writer.name} wrote {len(manifest.segments)} segment(s) for a "
            f"{len(slide_pngs)}-slide deck. Nothing was saved.")
    top_up_short(manifest, slide_pngs, content, writer, style=style,
                 course_context=course_context, targets=targets, log=log,
                 seconds_per_slide=secs)
    # Drafting is not free either. Said after the top-up, so it covers every
    # call this step made rather than only the first one.
    drafted = getattr(writer, "spend_usd", None)
    if isinstance(drafted, (int, float)) and drafted >= 0.0005:
        log(f"  drafting cost about ${drafted:.2f} "
            f"({writer.prompt_tokens:,} tokens in, "
            f"{writer.output_tokens:,} out)")
        manifest.draft_cost_usd = round(float(drafted), 4)
    manifest.project_id = deck.stem
    (work / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    words = sum(len(s.spoken_text.split()) for s in manifest.segments)
    log(f"{len(manifest.segments)} segments, ~{words} words, "
        f"source={manifest.script_source}")
    for line in length_report(manifest, int(secs * WORDS_PER_MINUTE / 60),
                              seconds_per_slide=secs):
        log(f"  {line}")
    return manifest, slide_pngs


def slide_targets(content, pages=None, seconds_per_slide: int | None = None) -> list[tuple]:
    """(low, high, why, kind) per slide, measured from the slide itself."""
    from realme.adapters.script_writer import SECONDS_PER_SLIDE, length_bands
    from realme.pipeline import weight as W
    import os
    secs = int(seconds_per_slide
               or os.environ.get("REALME_SECONDS_PER_SLIDE") or SECONDS_PER_SLIDE)
    lo, hi, _med = length_bands(secs)
    ceiling = int(secs * 140 / 60)
    out = []
    pages = pages or []
    for i, c in enumerate(content):
        w = W.from_content(c, pages[i] if i < len(pages) else None)
        band = w.band(lo, hi, ceiling)
        out.append((band[0], band[1], w.why, w.kind))
    return out


#: How far below its OWN band a slide must fall before it is worth asking
#: again. 0.8 leaves the band's width alone and catches the slides that were
#: summarised rather than taught.
SHORT_FRACTION = 0.8

#: Fraction of the contentful slides that must be short before the whole deck
#: is asked again; fewer short slides do not justify a second model call.
SHORT_DECK_FRACTION = 0.34


def top_up_short(manifest, slide_pngs, content, writer, *, style="",
                 course_context="", targets=None, log=_noop,
                 seconds_per_slide: int | None = None) -> int:
    """Measure the draft and ask again about the slides that came in short.

    The model tends to settle at about a hundred words a slide whatever
    length is requested, so Standard and Full arrive at the bottom of their
    band or below it; prompting alone does not fix this. Measuring the result
    and asking again -- about specific slides, with their own words and their
    own picture in front of it -- does.

    Each slide is judged against ITS OWN band, not the deck's median. A simple
    slide finished in seventy words is finished; a dense table or a figure that
    got seventy words was summarised.

    A divider is never asked about. A FIGURE always can be: a full-page diagram
    has almost no text of its own and is the case most in need of explaining.

    One pass, never a loop. If the second attempt is still short, the log
    says so.
    """
    import os
    if os.environ.get("REALME_NO_TOPUP"):
        return 0
    expand = getattr(writer, "expand_short", None)
    if expand is None or not manifest.segments:
        return 0
    targets = targets or slide_targets(content, seconds_per_slide=seconds_per_slide)
    judged, short, wanted = [], [], {}
    for seg in manifest.segments:
        i = seg.slide_index
        if i >= len(targets):
            continue
        lo, hi, _why, kind = targets[i]
        if kind == "divider" or not lo:
            continue               # meant to be brief; nothing is owed
        judged.append(i + 1)
        wanted[i + 1] = lo
        if len(seg.spoken_text.split()) < lo * SHORT_FRACTION:
            short.append(i + 1)
    if not judged or len(short) < max(1, round(len(judged) * SHORT_DECK_FRACTION)):
        return 0

    log(f"  {len(short)} of {len(judged)} slides came in under their own band "
        f"(slide {', '.join(str(n) + ' wanted ' + str(wanted[n]) for n in short[:4])}"
        + (", …" if len(short) > 4 else "") + "); asking once for what is missing")
    current = {s.slide_index + 1: s.spoken_text for s in manifest.segments}
    try:
        got = expand(slide_pngs, short, current, style=style,
                     course_context=course_context,
                     seconds_per_slide=seconds_per_slide,
                     targets={n: targets[n - 1] for n in short
                              if n - 1 < len(targets)})
    except Exception as e:
        log(f"  ! the second pass failed, keeping the first draft: {e}")
        return 0

    by_number = {s.slide_index + 1: s for s in manifest.segments}
    grew = 0
    for n, block in got.items():
        seg = by_number.get(n)
        if seg is None:
            continue
        before = len(seg.spoken_text.split())
        seg.spoken_text = block["spoken_text"]
        if block.get("cues"):
            seg.cues = block["cues"]
        grew += 1
        log(f"    slide {n}: {before} -> {len(seg.spoken_text.split())} words")
    still = [n for n in short if n not in got]
    if still:
        log(f"    slide(s) {', '.join(map(str, still))} came back no longer; "
            f"left as they were")
    return grew


def length_report(manifest, limit_words: int | None = None,
                  seconds_per_slide: int | None = None) -> list[str]:
    """
    How the narration lengths came out across the deck.

    Two faults are caught, and they pull in opposite directions.

    Uniformity: a deck whose title slide and whose densest derivation run the
    same length is being written to a quota rather than to the slides, and no
    individual block looks wrong when that happens.

    A low median: the whole deck sitting below the band for the setting that
    was chosen. "Shorter than the LIMIT" is never a fault -- the limit is a
    ceiling, and a section divider that gets fifty words is correct. But each
    of the three settings has a band an ordinary slide should land in, and a
    median far below it suggests the setting is not reaching the model.
    """
    from statistics import median
    counts = [len(s.spoken_text.split()) for s in manifest.segments]
    if not counts:
        return []
    med = median(counts)
    out = [f"narration: median {int(med)} words/slide, "
           f"range {min(counts)}-{max(counts)}"
           + (f", limit {limit_words}" if limit_words else "")]
    if seconds_per_slide:
        from realme.adapters.script_writer import length_bands
        lo, hi, _ = length_bands(seconds_per_slide)
        out[-1] += f", typical band {lo}-{hi}"
        if len(counts) >= 4 and med < lo * 0.8:
            out.append(f"NOTE: the median slide is {int(med)} words, well "
                       f"below the {lo}-{hi} band for this length setting. "
                       f"Either the deck really is that light, or the setting "
                       f"is not reaching the model.")
    spread = (max(counts) - min(counts)) / med if med else 0.0
    if len(counts) >= 4 and spread < 0.35:
        out.append(f"NOTE: every slide is within {spread * 100:.0f}% of the "
                   f"same length. A deck where the title slide and the "
                   f"densest slide take the same time is written to a quota, "
                   f"not to the slides.")
    over = [c for c in counts if limit_words and c > limit_words * 1.15]
    if over:
        out.append(f"NOTE: {len(over)} slide(s) exceed the {limit_words}-word "
                   f"limit, the longest by "
                   f"{max(over) - limit_words} words.")
    return out


def load_script(outdir: Path, path: Path | None = None) -> Manifest:
    """The project's script, or a specific manifest file.

    `path` exists so a revision waiting to be accepted is read through the same
    function as the live one, so the two cannot drift apart.
    """
    p = Path(path) if path else Path(outdir) / "_work" / "manifest.json"
    if not p.is_file():
        # `--script imported` with no imported script usually means the import
        # went to one folder and the render was pointed at another. pathlib's
        # FileNotFoundError names only the absent file, so list the project
        # folders that do hold a script.
        from realme.core.env import data_home
        here = Path(outdir).resolve()
        seen = []
        for root in {here.parent, Path.cwd(), data_home() / "projects"}:
            try:
                seen += [m.parent.parent for m in root.glob("*/_work/manifest.json")]
            except OSError:
                continue
        found = sorted({str(d) for d in seen})
        msg = [f"No script in {here}.",
               "",
               "  `--script imported` reuses a script that `realme "
               "import-script` has already",
               "  written into the project. Nothing has been written into "
               "this one."]
        if found:
            msg += ["", "  There is a script in:"]
            msg += [f"      {d}" for d in found[:6]]
            msg += ["", "  Either render into that folder with -o, or import "
                    "the notes into this one:",
                    f"      realme import-script <notes.txt> --project "
                    f"{here.name}"]
        else:
            msg += ["", "  Import the notes first:",
                    f"      realme import-script <notes.txt> --project "
                    f"{here.name}"]
        raise FileNotFoundError("\n".join(msg))
    return Manifest.model_validate_json(read_text(p))


def save_script(outdir: Path, manifest: Manifest, path: Path | None = None) -> Path:
    p = Path(path) if path else Path(outdir) / "_work" / "manifest.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    # Editing the text invalidates measured durations. Drop them rather than
    # carrying a stale number that captions would silently trust.
    for seg in manifest.segments:
        seg.measured_audio_s = None
    p.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return p


def estimate_cost(manifest: Manifest, usd_per_million_chars: float) -> dict:
    chars = sum(len(s.spoken_text) for s in manifest.segments)
    return {"characters": chars,
            "estimated_usd": round(chars / 1_000_000 * usd_per_million_chars, 3)}


# ---------------------------------------------------------------- phase 2


#: How many slide videos are made at once. Each is one ffmpeg process, and
#: x264 already uses a few threads per process, so half the processors (at
#: most four) keeps the machine responsive. REALME_VIDEO_WORKERS overrides it;
#: 1 makes them one after another, in slide order.
def video_workers() -> int:
    import os
    env = os.environ.get("REALME_VIDEO_WORKERS", "").strip()
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    return max(1, min(4, (os.cpu_count() or 2) // 2))


#: REALME_EARLY_VIDEOS: "0" -- slide videos only after all the audio; "1" --
#: during recording whatever the engine; unset -- during recording for a
#: hosted voice, after recording for the revised CPU clone. "auto" restores
#: the spare-thread policy used for local voice comparisons.
EARLY_ENV = "REALME_EARLY_VIDEOS"
OVERLAP_TRIALS = {"s2": 3, "s3": 2, "s4": 2}


def _overlap_trial(pre):
    import os
    mode = os.environ.get(EARLY_ENV, "").strip().lower()
    if (mode in OVERLAP_TRIALS and pre is not None and not pre.network
            and getattr(getattr(pre, "base", None), "defer_slide_videos", False) is True):
        return mode
    return None


def early_video_plan(pre) -> tuple[int, int | None] | None:
    """(videos at once, encoder threads each) to make slide videos while
    recording, or None to make them afterwards.

    Hosted voices can overlap the full video pool. The revised local clone
    defaults to deferred video. S2–S4 request a single encoder. The older
    auto/forced modes budget one or two encoders from spare threads."""
    import os
    want = os.environ.get(EARLY_ENV, "").strip()
    if pre is None or want == "0":
        return None
    if pre.network:
        return video_workers(), None
    trial = _overlap_trial(pre)
    if trial:
        return 1, OVERLAP_TRIALS[trial]
    base = getattr(pre, "base", None)
    if want not in ("1", "auto") and getattr(base, "defer_slide_videos", False) is True:
        return None
    per = getattr(base, "threads", None)
    if not per:
        try:
            from realme.adapters.tts_qwen3_dll import default_threads
            per = default_threads()
        except Exception:
            per = 6
    spare = (os.cpu_count() or 2) - max(1, getattr(pre, "n", 1)) * int(per)
    if spare < 2:
        return (1, 1) if want == "1" else None
    workers = 1 if spare < 6 else 2
    return workers, max(1, spare // workers)


class _EarlyVideos:
    """Slide videos made while later slides are still being recorded.

    Used for a hosted voice, where the computer spends a recording waiting
    for Google, and for a local one when the processor has threads the engine
    leaves free (`early_video_plan`). Same encoder and the same jobs `_make_slide_videos` would run; the ledger
    is still written from the render's own thread, at `finish`, in slide
    order.
    """

    def __init__(self, workers: int, log=print, threads: int | None = None, trial=None):
        from concurrent.futures import ThreadPoolExecutor
        self.pool = ThreadPoolExecutor(max_workers=max(1, workers))
        self.futures: list = []
        self.log = log
        self.threads = threads
        self.trial = trial
        self.tail = None
        self.transferred = 0
        self.tail_limit = 0

    def submit(self, job: dict) -> None:
        kw = dict(job["kwargs"])
        if self.threads:
            kw["threads"] = self.threads
        if self.trial in ("s3", "s4"):
            kw["filter_threads"] = 1
            kw["below_normal"] = self.trial == "s4"
        self.futures.append((job, self.pool.submit(
            compose.render_segment, *job["args"], **kw)))

    def _expand(self):
        """Only unstarted jobs may move. Reserve a slot for an in-flight encode."""
        from concurrent.futures import ThreadPoolExecutor
        pending = []
        running = []
        for i, (job, fut) in enumerate(self.futures):
            if fut.cancel():
                pending.append((i, job))
            elif not fut.done():
                running.append(fut)
        self.transferred = len(pending)
        self.tail_limit = min(video_workers(), len(pending) + len(running))
        if not pending:
            return
        self.tail = ThreadPoolExecutor(max_workers=self.tail_limit)
        # This wait cannot deadlock: the encoder belongs to the original
        # one-worker pool. Its result is checked in slide order below.
        for fut in running:
            self.tail.submit(fut.result)
        for i, job in pending:
            self.futures[i] = (job, self.tail.submit(
                compose.render_segment, *job["args"], **job["kwargs"]))
        self.log(f"  after audio: {len(pending)} queued videos, limit {self.tail_limit}")

    def finish(self, seg_videos: list, ledger, progress=lambda f: None) -> None:
        n = len(self.futures)
        if n:
            self.log(f"Creating {n} slide video{'s' if n != 1 else ''} "
                     f"(begun while recording)")
        try:
            if self.trial:
                self._expand()
            for k, (job, fut) in enumerate(self.futures, 1):
                mp4 = fut.result()            # re-raises a failed encode
                if job["vk"] is not None:
                    ledger.put(job["vk"], mp4, duration_of(mp4))
                seg_videos[job["at"]] = mp4
                self.log(f"  slide video {k} of {n} (slide {job['slide']})")
                progress(k / n)
        except BaseException:
            self.cancel()
            raise
        self.pool.shutdown(wait=True)
        if self.tail:
            self.tail.shutdown(wait=True)

    def cancel(self) -> None:
        for _job, fut in self.futures:
            fut.cancel()
        self.pool.shutdown(wait=False)
        if self.tail:
            self.tail.shutdown(wait=False, cancel_futures=True)


def _make_slide_videos(jobs: list[dict], seg_videos: list, ledger, *,
                       log=print, progress=lambda f: None,
                       workers: int | None = None) -> int:
    """Encode the slide videos that the ledger could not serve.

    Several at once when the machine has the processors for it. Results land
    in `seg_videos` at their own slide's position whatever order they finish
    in, and the ledger is updated here, in the calling thread, so its file is
    never written by two threads at once. If one fails, the others are
    cancelled and the first error is raised. Return the worker limit used.
    """
    if not jobs:
        return 0
    n = workers or video_workers()
    n = max(1, min(n, len(jobs)))
    log(f"Creating {len(jobs)} slide video{'s' if len(jobs) != 1 else ''}"
        + (f", {n} at a time" if n > 1 else ""))

    def one(job):
        return compose.render_segment(*job["args"], **job["kwargs"])

    def done(job, mp4, k):
        if job["vk"] is not None:
            ledger.put(job["vk"], mp4, duration_of(mp4))
        seg_videos[job["at"]] = mp4
        log(f"  slide video {k} of {len(jobs)} (slide {job['slide']})")
        progress(k / len(jobs))

    if n == 1:
        for k, job in enumerate(jobs, 1):
            done(job, one(job), k)
        return n
    from concurrent.futures import ThreadPoolExecutor, as_completed
    with ThreadPoolExecutor(max_workers=n) as pool:
        futures = {pool.submit(one, job): job for job in jobs}
        k = 0
        try:
            for fut in as_completed(futures):
                mp4 = fut.result()            # re-raises a failed encode
                k += 1
                done(futures[fut], mp4, k)
        except BaseException:
            for f in futures:
                f.cancel()
            raise
    return n

def voice_identity(tts) -> str:
    """Use the audio cache fingerprint without exporting its private inputs."""
    return hashlib.sha256(tts.voice_fingerprint().encode("utf-8")).hexdigest()


def saved_video_settings(record):
    """Keep editing tied to the source clips, even after a server restart."""
    return {k: record[k] for k in ("slide_mode", "sparse_crf", "sparse_keyframe_s")
            if k in record}


def render(deck: Path, outdir: Path, manifest: Manifest, tts, *, layout="slide_only",
           width=1920, height=1080, fps=30, signalling="highlight",
           mode: str = "natural", pause_scale: float = 1.0,
           fresh: bool = False, suffix: str = "",
           check_audio: bool = True, log=_noop, progress=_noop, saved_encoding=None) -> dict:
    """Synthesize, composite, caption, verify. Resumable at segment granularity."""
    deck, outdir = Path(deck), Path(outdir)
    work = outdir / "_work"
    work.mkdir(parents=True, exist_ok=True)
    ledger = RenderLedger(work / "ledger.json")

    log("Preflight")
    # Inserted videos are joined at the very end; a missing one must stop the
    # render here, before an hour of recording, not after it.
    from realme.pipeline import inserts as INS
    inserts = INS.check_files(outdir)
    saved_mode = None if saved_encoding is None else saved_encoding.get("slide_mode", "classic")
    slide_mode = compose.slide_mode(fps, inserts=bool(inserts), layout=layout, saved=saved_mode)
    video_variant = "" if slide_mode == "classic" else f"|still-v1={slide_mode}"
    log(f"Slide encoding: {slide_mode}")
    sparse = None
    if slide_mode == "sparse":
        sparse = (compose.SparseSettings.from_env() if saved_encoding is None else
                  compose.SparseSettings(saved_encoding.get("sparse_crf", 12),
                                         saved_encoding.get("sparse_keyframe_s", 6)))
    sparse_options = {}
    if sparse:
        video_variant += sparse.cache_suffix()
        sparse_options = dict(sparse_crf=sparse.crf, sparse_keyframe_s=sparse.keyframe_s)
        log(f"Sparse CRF {sparse.crf}, keyframe interval {sparse.keyframe_s}s")
    tts.preflight()
    render_voice = voice_identity(tts)

    slide_pngs = slides_mod.slide_pages(work / "slides")
    if not slide_pngs:
        pdf = slides_mod.deck_to_pdf(deck, work)
        slide_pngs = slides_mod.rasterize(pdf, work / "slides", width_px=width)

    total = len(manifest.segments)
    lexicon = Lexicon()

    # Measure the speaker's own pause rhythm once, from the baked reference,
    # so long-form narration inherits their natural spacing rather than a
    # uniform gap. Costs one ffmpeg pass and applies to the whole lecture.
    rhythm: dict = {}
    ref = getattr(tts, "reference_wav", None)
    if ref and Path(ref).exists():
        from realme.pipeline.prosody import measure_reference_pauses
        try:
            rhythm = measure_reference_pauses(ref)
            if rhythm.get("median_pause_s"):
                # Say what the rhythm BECOMES, not only what was measured.
                # The measurement was already reported; the gap it produces
                # is the number somebody listening to a slow lecture needs.
                from realme.pipeline.prosody import gap_ms as _g
                _kw = dict(mode=mode, pause_scale=pause_scale,
                           reference_pause_seconds=rhythm.get("median_pause_s"),
                           reference_longest_pause_seconds=rhythm.get("longest_pause_s"),
                           breath_pause_candidates=rhythm.get("breaths", 0))
                log(f"speaker rhythm: median pause {rhythm['median_pause_s']}s, "
                    f"{rhythm['breaths']} breath-length gaps "
                    f"-> {_g('A sentence.', **_kw)}ms after a sentence, "
                    f"{_g('a clause,', **_kw)}ms after a clause"
                    + (f" (pause scale {pause_scale:g})"
                       if abs(pause_scale - 1.0) > 1e-6 else ""))
        except Exception:
            rhythm = {}
    seg_videos = []
    all_warnings: list[str] = []
    all_cues: list = []
    # (utterance wav, terms it should contain) - collected during synthesis so
    # the acoustic pass knows exactly what to listen for and where.
    audio_claims: list[tuple[Path, list[str], str]] = []

    slide_words, visual = [], set()
    if signalling != "off":
        _pdf = slides_mod.deck_to_pdf(deck, work)
        slide_words = sig.extract_slide_words(_pdf)
        visual = sig.visual_slides(_pdf)
        if slide_words:
            log(f"signalling: text layer on {sum(1 for p in slide_words if p)} slides")
            if visual:
                log(f"  slides {sorted(n + 1 for n in visual)} look diagram-only "
                    f"- no text to cue from")
        else:
            log("signalling: no text layer in this deck - cues disabled")
    import time as _time

    def _spent(engine) -> float | None:
        """What this engine has spent so far, if it is the kind that spends.

        Asked of the adapter rather than switched on its name: a local engine
        has no such attribute, so it reports nothing.
        """
        from realme.pipeline.speak import spend_of
        return spend_of(engine)

    spend_before = _spent(tts)

    # The planned number of engine calls, logged before the first one.
    #
    # A hosted engine has a request allowance, and a render that runs out
    # stops part-way. Nothing is lost (every take is cached), but the budget
    # note says so in advance.
    try:
        from realme.pipeline.speak import plan_calls
        planned = plan_calls([sg.spoken_text for sg in manifest.segments],
                             tts, mode=mode)
        note = tts.budget_note(planned) if hasattr(tts, "budget_note") else ""
        if note:
            log(f"about {planned} engine calls for this deck")
            log(note)
    except Exception as e:                 # advisory; never blocks a render
        log(f"  (could not estimate the engine calls: {e})")

    # Several sentences at once, where the engine and the machine allow it,
    # recorded AHEAD of this loop into the files it would write and entered
    # in the ledger as they land. The loop waits only for the slide it is on,
    # so it finds that slide's sentences done; anything missed there, it
    # records itself. Where `early_video_plan` allows, the slide videos are
    # made as the loop goes, while later slides are still being recorded.
    pre = None
    early = None
    try:
        from realme.pipeline import prerecord
        pre = prerecord.start(manifest, tts, work / "audio", ledger, mode=mode,
                              fresh=fresh, log=log)
        plan = early_video_plan(pre)
        if plan is not None:
            early = _EarlyVideos(plan[0], log=log, threads=plan[1], trial=_overlap_trial(pre))
            if not pre.network:
                log(f"  slide videos made while recording: {plan[0]} at a "
                    f"time with {plan[1]} requested encoder thread"
                    f"{'s' if plan[1] != 1 else ''} each")
    except Exception as e:                 # never stands between you and a render
        log(f"  (recording ahead skipped: {e})")
        pre = None
    pre_keys = pre.keys if pre is not None else None

    def _progress(f):
        progress(f)

    done_slides = 0
    #: Wall clock, and the part of it spent waiting for the engine.
    #:
    #: Both, because they answer different questions and differ by a lot: a
    #: hosted render is minutes of engine and then minutes of ffmpeg, while a
    #: local one is hours of engine and the same minutes of ffmpeg. "How long
    #: did that take" wants the first; "is the engine or my machine the slow
    #: part" wants the second.
    render_t0 = _time.perf_counter()
    spoke_total = reused_total = redone_total = 0
    synth_total = 0.0
    # Deferred videos share the same job list. Only this thread updates
    # the ledger and places completed videos in slide order.
    video_jobs: list[dict] = []
    try:
        for i, seg in enumerate(manifest.segments):
            # One line before the slide and one after, and nothing in between.
            #
            # A cloned utterance runs at about a fifth of real time, so a slide
            # is minutes of work: a line per slide shows progress without a
            # line per utterance.
            _t0 = _time.perf_counter()
            slide_spend_before = _spent(tts)
            log(f"slide {seg.slide_index + 1} of {len(slide_pngs)} "
                f"({len(seg.spoken_text.split())} words) ...")
            # Synthesis happens at the utterance level; the segment's wav is the
            # join of its utterances. Fixing one sentence re-renders one sentence.
            if pre is not None:
                pre.wait_for(seg.segment_id)
            try:
                utts = speak_segment(seg.spoken_text, tts, work / "audio",
                                     seg.segment_id, ledger, lexicon=lexicon,
                                     pace=seg.prosody.pace, rhythm=rhythm,
                                     mode=mode, pause_scale=pause_scale,
                                     reuse=not fresh, prerecorded=pre_keys,
                                     log=log)
            except QuotaExceeded as e:
                # Stopping at a quota is not a crash, and the state on disk is
                # not damaged: the ledger is written after every take, so what
                # has been paid for is recorded and keyed on its own text and
                # voice. Re-running the identical command resumes here.
                from realme.adapters.base import SpendCapReached
                log("")
                if isinstance(e, SpendCapReached):
                    log(f"Stopped at slide {seg.slide_index + 1} of "
                        f"{len(slide_pngs)}: the spending cap of "
                        f"${e.cap_usd:.2f} was reached.")
                    log(f"  {done_slides} slide(s) are finished and their audio "
                        f"is cached; none of it will be charged again.")
                    log("  Raise --max-spend and re-run the same command to "
                        "continue from this slide.")
                    raise
                log(f"Stopped at slide {seg.slide_index + 1} of {len(slide_pngs)}: "
                    f"this account has no engine requests left.")
                log(f"  {done_slides} slide(s) are finished and their audio is "
                    f"cached; none of it will be charged again.")
                if e.retry_after_s:
                    from realme.adapters.tts_gemini import _spell_wait
                    log(f"  The allowance returns in {_spell_wait(e.retry_after_s)}.")
                log("  Re-run the same command then and it continues from this "
                    "slide.")
                log("  Or finish it now at no cost with  --tts qwen3cpp  "
                    "(slower, local, and a different voice for the rest).")
                raise
            for u in utts:
                all_warnings.extend(u.warnings or [])
                if u.lexicon_terms and u.wav:
                    audio_claims.append((Path(u.wav), list(u.lexicon_terms),
                                         f"seg{seg.segment_id}.{u.index}"))
            wav = join_utterances(utts, work / "audio" / f"seg_{seg.segment_id:03d}.wav",
                                  lead_s=seg.prosody.lead_in_s,
                                  tail_s=seg.prosody.pause_after_s)
            seg.measured_audio_s = (duration_of(wav) - seg.prosody.lead_in_s
                                    - seg.prosody.pause_after_s)
            # Caption timings from the utterances themselves: exact, marker-free,
            # and with masked spans contributing silence rather than text.
            cursor = 0.0
            seg.spoken_cues = []
            for u_ in utts:
                if u_.text.strip() and not u_.is_mask:
                    seg.spoken_cues.append((round(cursor, 3),
                                            round(u_.duration_s or 0.0, 3), u_.text))
                cursor += (u_.duration_s or 0.0) + (u_.gap_ms / 1000.0)
            terms = sorted({t for u in utts for t in (u.lexicon_terms or [])})
            cost = getattr(utts, "cost", {"spoken": len(utts), "reused": 0,
                                          "synth_s": 0.0})
            spoke_total += cost.get("spoken", 0)
            reused_total += cost.get("reused", 0)
            redone_total += cost.get("rerecorded", 0)
            synth_total += float(cost.get("synth_s", 0.0) or 0.0)
            took = _time.perf_counter() - _t0
            how = (f"{cost['spoken']} spoken" if cost["spoken"] else "")
            if cost["reused"]:
                how += (", " if how else "") + f"{cost['reused']} reused"
            # A chunk the engine hurried was recorded twice on purpose. It is in
            # the spoken count either way, and saying so is what stops the number
            # looking like an error on a slide that was re-done.
            if cost.get("rerecorded"):
                how += ((", " if how else "")
                        + f"{cost['rerecorded']} re-recorded shorter")
            # What the slide cost, where it costs anything, logged as it is
            # spent. Always called an estimate: even with Google's own token
            # counts it is their published rate times their count, not an
            # invoice.
            money = ""
            spent_now = _spent(tts)
            if spent_now is not None and slide_spend_before is not None:
                delta = spent_now - slide_spend_before
                if delta >= 0.0005:
                    money = f", about ${delta:.2f}"
            log(f"  {seg.measured_audio_s:.0f}s of speech in {took:.0f}s "
                f"({len(utts)} utterance{'s' if len(utts) != 1 else ''}: "
                f"{how or 'nothing to say'}{money})"
                + (f", lexicon: {', '.join(terms)}" if terms else ""))

            # Cues are derived from the SPOKEN text and the MEASURED utterance
            # timings, so they cannot drift out of sync with the audio.
            cues = []
            if slide_words and seg.slide_index < len(slide_words):
                if seg.cues:
                    # The author said which words matter. Deriving cues is the
                    # fallback for when nobody has.
                    hits, cue_problems = sig.manual_cues(
                        seg.cues, seg.spoken_text, slide_words[seg.slide_index])
                    for why in cue_problems:
                        log(f"  cue, slide {seg.slide_index + 1}: {why}")
                        all_warnings.append(
                            f"slide {seg.slide_index + 1} cue {why}")
                else:
                    hits = sig.auto_cues(seg.spoken_text,
                                         slide_words[seg.slide_index])
                cues = sig.time_cues(hits, seg.spoken_text, utts, seg.slide_index,
                                     style=signalling,
                                     offset_s=seg.prosody.lead_in_s)
                if cues:
                    log(f"  {len(cues)} cues: " +
                        ", ".join(f"{c.phrase[:22]}@{c.start_s:.1f}s" for c in cues[:3])
                        + ("..." if len(cues) > 3 else ""))
                all_cues.extend(cues)

            if not 0 <= seg.slide_index < len(slide_pngs):
                # Render something rather than abandoning a long job, but never
                # silently: a segment pointing outside the deck means the script
                # and the slides disagree, and the finished video would show the
                # wrong picture under correct narration.
                log(f"  WARNING: segment {seg.segment_id} points at slide "
                    f"{seg.slide_index + 1} of a {len(slide_pngs)}-slide deck; "
                    f"using the nearest slide. The script and the deck disagree.")
                all_warnings.append(
                    f"segment {seg.segment_id}: slide_index {seg.slide_index} is "
                    f"outside the deck (0-{len(slide_pngs) - 1})")
            img = slide_pngs[max(0, min(seg.slide_index, len(slide_pngs) - 1))]
            # The PICTURE belongs in the key. Without it, a slide whose figure was
            # replaced but whose narration was not would score a cache hit and the
            # finished video would keep the old frame -- correct words over a
            # stale image, with nothing to indicate it. It also makes
            # re-rendering a revised deck cost only the slides that differ.
            from realme.pipeline.revise import slide_digest
            actual = slide_digest(img)
            if not seg.rerender and seg.slide_digest:
                # The author looked at what changed and said it does not matter.
                # Keying on the old picture makes the ledger return the previous
                # frame, so a minor change such as a removed logo costs no
                # re-render.
                digest = seg.slide_digest
                log(f"  slide {seg.slide_index + 1}: reusing the previous frame, "
                    f"as asked")
            else:
                digest = actual
            # Pace, lead-in and tail shape the audio under this picture, so they
            # are part of what the video IS.
            pr = seg.prosody
            # The gaps BETWEEN utterances belong in the key too.
            #
            # They are applied when the utterances are joined, not when they are
            # synthesised, so a change to `pause_scale`, to `--prosody-mode`, or
            # to an authored [[pause]] leaves every cached utterance valid and
            # only the join different. Without them in the key the video would
            # be a cache hit and the change would not reach it.
            gaps = "+".join(str(u.gap_ms) for u in utts)
            # And the audio itself: which takes, at what length. The written
            # narration is not enough, because the audio is made from what the
            # text layer turns it into -- and that changes without the words
            # changing: a lexicon entry, a change to how money or markup is
            # read, a saved voice speed, Gemini's pace correction. A take's file
            # is named by its own content key, so the names and lengths identify
            # the audio.
            heard = RenderLedger.key("audio", "|".join(
                f"{Path(u.wav).name}:{(u.duration_s or 0):.3f}" for u in utts
                if u.wav), "")
            # Everything else that is drawn into the picture: WHICH cues, where
            # on the slide and when (a count alone would miss an edited cue word,
            # or a cue moved by a re-timed sentence), and the frame rate the
            # video is encoded at.
            drawn = RenderLedger.key("cues", ";".join(
                f"{c.phrase}|{c.style}|{c.start_s:.3f}-{c.end_s:.3f}|"
                f"{c.box.x0:.4f},{c.box.y0:.4f},{c.box.x1:.4f},{c.box.y1:.4f}"
                for c in cues), "")
            vk = RenderLedger.key(
                "video",
                f"{seg.spoken_text}|pace={pr.pace:.3f}|in={pr.lead_in_s:.2f}"
                f"|out={pr.pause_after_s:.2f}|gaps={gaps}|audio={heard}",
                f"{tts.voice_fingerprint()}|{layout}|{width}x{height}@{fps}"
                f"|sig={signalling}:{len(cues)}:{drawn}|img={digest}{video_variant}")
            # Retained faulty takes can change on each render even when their
            # filenames and durations are identical. Never reuse their MP4.
            faulty = any(u.faulty for u in utts)
            vhit = None if fresh or faulty else ledger.get(vk)
            if vhit:
                seg_videos.append(Path(vhit["path"]))
                # Only a cache HIT actually reuses the old frame. Recording the
                # old digest on a miss would claim the video holds a picture it
                # does not, and the next revision would compare against the
                # wrong one. A miss happens when the narration is edited on a
                # slide the author asked to reuse: the text is in the key, so
                # there is no hit and the NEW picture gets rendered.
                seg.slide_digest = digest
            else:
                video_jobs.append({
                    "at": len(seg_videos), "vk": None if faulty else vk, "slide": seg.slide_index + 1,
                    # the mp4 is written by compose.render_segment, below
                    "args": (img, wav, work / "video" / f"{RenderLedger.stem(vk)}.mp4"),
                    "kwargs": dict(width=width, height=height, fps=fps,
                                   layout=layout, cues=cues, slide_mode=slide_mode, sparse=sparse)})
                if early is not None:
                    early.submit(video_jobs[-1])
                seg_videos.append(None)          # filled in below
                seg.slide_digest = actual
                if digest != actual:
                    log(f"  slide {seg.slide_index + 1}: could not reuse the "
                        f"previous frame (the narration changed), so the new "
                        f"picture will be rendered")
            done_slides = i + 1
            # The audio is most of the time; the videos are the rest.
            _progress((i + 1) / total * (0.8 if video_jobs else 1.0))
    except BaseException:
        # Stopped part-way (a quota, a fault): what was recorded is in the
        # ledger already; stop the helpers rather than leave them running.
        if pre is not None:
            pre.close()
        if early is not None:
            early.cancel()
        raise

    pre_stats = pre.finish() if pre is not None else {
        "keys": set(), "spoken": 0, "synth_s": 0.0, "engines": 1}
    video_t0 = _time.perf_counter()
    if early is not None:
        early.finish(seg_videos, ledger,
                     progress=lambda f: _progress(0.8 + 0.2 * f))
        video_width = min(max(plan[0], early.tail_limit), len(video_jobs))
    else:
        video_width = _make_slide_videos(video_jobs, seg_videos, ledger, log=log,
                                         progress=lambda f: _progress(0.8 + 0.2 * f))
    #: The video stage's time after the last slide's audio: all of it when
    #: the videos are made afterwards, what was left when made alongside.
    video_after_s = round(_time.perf_counter() - video_t0, 1)

    log("Assembling master")
    (work / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    # A draft render must not land on top of a finished one: both would be
    # <project>.mp4, so `suffix` gives the draft its own name.
    name = manifest.project_id + suffix
    master, srt, vtt, ch, report, placed = _join_master(
        outdir, manifest, seg_videos, name, width=width, height=height,
        fps=fps, log=log)
    # Which voice made this, recorded in the report file.
    report["voice"] = getattr(tts, "name", tts.__class__.__name__)
    report["is_draft"] = not getattr(tts, "is_voice_clone", False)

    # Rung 5: ask the audio which pronunciation it actually contains. This is
    # the only check in the system that inspects the WORDS rather than the file.
    if check_audio and audio_claims:
        # The video is already made. The acoustic check is a verification step
        # on top of it, so a missing optional package must not lose the
        # finished render.
        #
        # Declining to verify is not a pass, so the report says NOT RUN and
        # names what to install. The check runs only when the deck uses
        # lexicon terms.
        # The try covers the RUN, not just the import. `scipy.fft` is imported
        # inside the function that uses it, so importing this module succeeds
        # on a machine without scipy and the failure arrives one call later.
        try:
            from realme.verify.acoustic import AcousticVerifier, summarize
            av = AcousticVerifier(tts, lexicon, work / "templates")
            verdicts = []
            for wav, terms, label in audio_claims:
                verdicts.extend(av.check_utterance(wav, terms, label=label))
        except ImportError as e:
            missing = getattr(e, "name", None) or str(e)
            report["audio_check"] = {
                "verdict": f"NOT RUN: {missing} is not installed",
                "terms_checked": 0, "confirmed_correct": 0,
                "mispronounced": [], "inconclusive": [],
                "fix": f"pip install {missing}",
            }
            log(f"audio check: NOT RUN -- {missing} is not installed "
                f"(pip install {missing}). The video is finished; only the "
                f"pronunciation verification was skipped.")
            all_warnings.append(
                f"acoustic check skipped: {missing} not installed")
        else:
            report["audio_check"] = summarize(verdicts)
            log(f"audio check: {report['audio_check']['verdict']}")
            for err in av.synth_errors[:5]:
                log(f"  template not synthesised - {err}")
            if report["audio_check"]["mispronounced"]:
                report["verdict"] = (
                    "FAIL: mispronounced "
                    + ", ".join(sorted({m["term"] for m in
                                        report["audio_check"]["mispronounced"]})))
    report["lint_warnings"] = sorted(set(all_warnings))
    report["cues"] = len(all_cues)
    report["render_s"] = round(_time.perf_counter() - render_t0, 1)
    report["recording_s"] = round(synth_total + pre_stats["synth_s"], 1)
    report["videos_after_audio_s"] = video_after_s
    report["videos_during_recording"] = early is not None
    report["video_workers"] = video_width
    report["videos_encoded"] = len(video_jobs)
    report["slide_mode"] = slide_mode
    report.update(sparse_options)
    if early and early.trial:
        report.update(video_trial=early.trial, video_workers_during=1,
                      video_workers_after=early.tail_limit, videos_transferred=early.transferred)
    if pre_stats["spoken"]:
        # Wall clock from the recorder's start until every sentence was in:
        # the recording's own time, apart from the rest of the render.
        if pre_stats.get("wall_s"):
            report["recording_wall_s"] = pre_stats["wall_s"]
        report["recording_engines"] = pre_stats["engines"]
        if (pre_stats.get("batch") or 1) > 1:
            report["recording_batch"] = pre_stats["batch"]
    report["takes_spoken"] = spoke_total
    report["takes_reused"] = reused_total
    if redone_total:
        report["takes_rerecorded"] = redone_total

    # The whole render's cost, once, at the end -- and in the report file, so
    # a term's worth of lectures can be added up later. Metered token counts
    # make this a good estimate at Google's published rate; it is still an
    # estimate, not an invoice.
    spend_after = _spent(tts)
    drafted = float(getattr(manifest, "draft_cost_usd", 0.0) or 0.0)
    if drafted:
        report["draft_cost_usd"] = round(drafted, 4)
    if spend_before is not None and spend_after is not None:
        total = spend_after - spend_before
        if total >= 0.0005:
            metered = getattr(tts, "all_metered", True)
            basis = ("token counts returned by the API" if metered
                     else "audio duration at 32 tokens a second")
            report["estimated_cost_usd"] = round(total, 4)
            report["estimated_cost_basis"] = basis
            # Built outside the f-string on purpose: a nested quote inside
            # braces is a syntax error before Python 3.11, and this package
            # says 3.11 or newer.
            how_known = ("metered by Google" if metered
                         else "estimated from the audio length")
            log(f"estimated cost of this render: about ${total:.2f} "
                f"({how_known}; not an invoice)")
            if drafted:
                log(f"  plus about ${drafted:.2f} for the drafting, "
                    f"so about ${total + drafted:.2f} for the whole project")
                report["estimated_total_usd"] = round(total + drafted, 4)
    if all_cues:
        (outdir / f"{name}_cues.json").write_text(
            json.dumps(sig.cue_report(all_cues), indent=2), encoding="utf-8")
    (outdir / f"{name}_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    _write_cut_list(outdir, name, manifest, master, placed, width=width,
                    height=height, fps=fps, layout=layout,
                    signalling=signalling, voice=report.get("voice", ""), encoding=report)
    # Publish the assembly only after the master and cut list are written.
    # Keep the measured script for re-joining and partial re-recording.
    _record_assembly(work, {
        "name": name, "seg_videos": [str(v) for v in seg_videos],
        "width": width, "height": height, "fps": fps, "layout": layout,
        "signalling": signalling, "voice": report["voice"], "slide_mode": slide_mode,
        **sparse_options,
        "voice_identity": render_voice, "is_draft": report["is_draft"],
        "manifest": json.loads(manifest.model_dump_json())})
    log(report["verdict"])
    return {"master": master, "srt": srt, "vtt": vtt, "chapters": ch, "report": report}


def _join_master(outdir: Path, manifest: Manifest, seg_videos: list,
                 name: str, *, width: int, height: int, fps: int, log=_noop):
    """Captions, chapters, the joined master and its verification.

    Shared by a render and by `reassemble`, so a video inserted between the
    slides moves the captions, the chapters and the duration check exactly as
    it moves the picture, whichever of the two put it there.
    """
    from realme.pipeline import inserts as INS
    outdir = Path(outdir)
    work = outdir / "_work"
    stem = outdir / name
    placed = INS.layout(outdir, manifest, width=width, height=height,
                        fps=fps, log=log)
    if placed:
        log(f"{len(placed)} inserted video(s): " + ", ".join(
            f"{p.title} after slide {p.insert.after_slide}" for p in placed))
    srt = captions.write_srt(manifest.segments, stem.with_suffix(".srt"),
                             inserts=placed)
    vtt = captions.write_vtt(manifest.segments, stem.with_suffix(".vtt"),
                             inserts=placed)
    ch = captions.write_chapters(manifest.segments,
                                 outdir / f"{name}_chapters.txt", inserts=placed)
    silent = compose.concat(INS.interleave(seg_videos, placed),
                            work / "master_nosub.mp4")
    master = compose.mux_subtitles(silent, srt, stem.with_suffix(".mp4"))
    log("Verifying")
    report = verify(master, manifest, extra_s=INS.seconds(placed))
    if placed:
        report["inserts"] = [{"title": p.title,
                              "after_slide": p.insert.after_slide,
                              "duration_s": round(p.duration, 2)}
                             for p in placed]
    return master, srt, vtt, ch, report, placed


def _write_cut_list(outdir: Path, name: str, manifest: Manifest, master: Path,
                    placed, *, width, height, fps, layout, signalling, voice, encoding=None):
    """The cut list: exact per-slide boundaries, for splicing this video later.

    `_chapters.txt` looks like it would serve, and does not: it rounds to
    whole seconds because YouTube wants "12:34", and a second of error per
    cut lands mid-word and accumulates down the file. The precision exists
    here and nowhere else, so it is written down while it is known.

    Emitted for every render, including ones nobody plans to revise, so it
    exists whenever a splice is needed later.

    Inserted videos are listed apart from the slides (`inserts`), and every
    slide after one starts that much later, so `split` still cuts exactly at
    a slide and a part keeps the insert that follows its last slide.
    """
    cuts, spans, clock = [], [], 0.0

    def add_inserts(after_index):
        nonlocal clock
        for p in placed or []:
            if p.after_index == after_index:
                spans.append({"title": p.title,
                              "after_slide": p.insert.after_slide,
                              "file": p.insert.file,
                              "start_s": round(clock, 3),
                              "end_s": round(clock + p.duration, 3)})
                clock += p.duration

    add_inserts(-1)
    for i, seg in enumerate(manifest.segments):
        if i:
            add_inserts(i - 1)
        lead = seg.prosody.lead_in_s
        audio = seg.measured_audio_s or 0.0
        tail = seg.prosody.pause_after_s
        cuts.append({
            "slide": seg.slide_index + 1,
            "segment_id": seg.segment_id,
            "start_s": round(clock, 3),
            "end_s": round(clock + lead + audio + tail, 3),
            "speech_start_s": round(clock + lead, 3),
            "speech_end_s": round(clock + lead + audio, 3),
            "slide_digest": seg.slide_digest,
            "words": len(seg.spoken_text.split()),
        })
        clock += lead + audio + tail
    if manifest.segments:
        add_inserts(len(manifest.segments) - 1)
    data = {
        "version": 1,
        "project_id": manifest.project_id,
        "master": Path(master).name,
        "total_s": round(clock, 3),
        # What a spliced-in segment must match to sit beside these without a
        # visible or audible seam.
        "render": {"width": width, "height": height, "fps": fps,
                   "layout": layout, "signalling": signalling,
                   "voice": voice, **saved_video_settings(encoding or {})},
        "segments": cuts,
    }
    if spans:
        data["inserts"] = spans
    (Path(outdir) / f"{name}_segments.json").write_text(
        json.dumps(data, indent=2), encoding="utf-8")


#: One assembly record per output name (`<name>.json`), so a draft render and
#: the finished one each keep theirs. `assembly.json` beside it is the one
#: "apply the inserts" acts on when no name is given: the finished render
#: when there is one, otherwise the latest draft.
ASSEMBLY_DIR = "assembly"


def _write_json_atomic(path: Path, data: dict) -> None:
    import os, tempfile
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp",
                               dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(data, indent=2))
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _record_assembly(work: Path, rec: dict) -> None:
    """Remember what a render was made of, under its own output name.

    Each output name keeps its own record, so a draft (which saves to
    `<project>_draft.mp4`) cannot displace the finished render's. The default
    `assembly.json` follows the finished render; a draft takes it only as
    described below.
    """
    work = Path(work)
    _write_json_atomic(work / ASSEMBLY_DIR / f"{rec['name']}.json", rec)
    default = work / "assembly.json"
    take = not rec.get("is_draft")
    if not take:
        # A draft becomes the default only when there is no finished render
        # to protect: none recorded, or one whose videos are gone.
        try:
            cur = json.loads(read_text(default)) if default.is_file() else None
        except (OSError, ValueError):
            cur = None
        take = (cur is None or cur.get("is_draft") or cur.get("name") == rec["name"]
                or not all(Path(v).is_file() for v in cur.get("seg_videos", [])))
    if take:
        _write_json_atomic(default, rec)


def assemblies(pdir: Path) -> dict[str, dict]:
    """Every render this lecture can re-join, by output name."""
    out = {}
    d = Path(pdir) / "_work" / ASSEMBLY_DIR
    for f in sorted(d.glob("*.json")) if d.is_dir() else []:
        try:
            out[f.stem] = json.loads(read_text(f))
        except (OSError, ValueError):
            continue
    return out


def _script_changes(rendered: Manifest, now: Manifest) -> list[str]:
    """How the script differs from the one a render was made from, in words.

    Only what the render consumed: which slides, their words, pacing and
    cues. Measured durations, digests and revision flags are the render's
    own output and are not edits.
    """
    def shape(s):
        p = s.prosody
        return (s.slide_index, s.spoken_text.strip(), round(p.pace, 3),
                round(p.lead_in_s, 2), round(p.pause_after_s, 2),
                tuple(s.cues), s.layout)

    was = {s.segment_id: s for s in rendered.segments}
    is_ = {s.segment_id: s for s in now.segments}
    said = []
    added = [i for i in is_ if i not in was]
    gone = [i for i in was if i not in is_]
    if added:
        said.append(f"{len(added)} slide(s) added")
    if gone:
        said.append(f"{len(gone)} slide(s) removed")
    edited = [is_[i].slide_index + 1 for i in is_
              if i in was and shape(is_[i]) != shape(was[i])]
    if edited:
        said.append("slide(s) " + ", ".join(map(str, edited[:6]))
                    + (" ..." if len(edited) > 6 else "") + " edited")
    if (not said and [s.segment_id for s in rendered.segments]
            != [s.segment_id for s in now.segments]):
        said.append("slides reordered")
    return said


def reassemble(pdir: Path, log=print, *, name: str | None = None) -> dict:
    """Re-join a render with the project's inserts as they are now.

    Nothing is recorded or drawn: the slide videos of that render are joined
    again, with each inserted video in its place, and the captions,
    chapters, cut list and verification follow. Seconds, not a render.

    `name` picks the render by its output name (`lecture_draft` for a draft);
    without it, the finished render, or the latest draft when there is none.
    If the script has been edited since that render the videos no longer
    match it, and this says so and asks for a render rather than joining.
    """
    pdir = Path(pdir)
    if name:
        f = pdir / "_work" / ASSEMBLY_DIR / f"{Path(name).stem}.json"
        if not f.is_file():
            known = ", ".join(f"{n}.mp4" for n in assemblies(pdir)) or "none"
            raise MediaError(f"No render called {Path(name).stem}.mp4 to "
                             f"re-join (this lecture has: {known}).")
    else:
        f = pdir / "_work" / "assembly.json"
    if not f.is_file():
        raise MediaError("This lecture's last render did not record what "
                         "inserts need. Render it once; after that inserts "
                         "can be added and applied without rendering.")
    try:
        a = json.loads(read_text(f))
        seg_videos = [Path(v) for v in a["seg_videos"]]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise MediaError(f"The record of the last render ({f.name}) could not "
                         f"be read ({e}). Render the lecture again.")
    missing = [v.name for v in seg_videos if not v.is_file()]
    if missing:
        raise MediaError(f"{len(missing)} slide video(s) of the last render are "
                         f"gone ({missing[0]}...). Render the lecture again.")
    current = load_script(pdir)
    target = f"{a.get('name', current.project_id)}.mp4"
    if a.get("manifest"):
        manifest = Manifest.model_validate(a["manifest"])
        changes = _script_changes(manifest, current)
        if len(seg_videos) != len(manifest.segments):
            changes.append("the render's record does not match its slides")
    else:
        # An older record without the rendered script. The live script will
        # do only if it still lines up with the videos and still has the
        # measured durations a save would have cleared.
        manifest = current
        changes = []
        if len(seg_videos) != len(current.segments):
            changes.append(f"it has {len(current.segments)} slides and the "
                           f"render had {len(seg_videos)}")
        elif any(s.measured_audio_s is None for s in current.segments):
            changes.append("it was edited and saved")
    if changes:
        raise MediaError(
            f"The script has changed since {target} was rendered ("
            + "; ".join(changes) + "), so its slide videos no longer match "
            "it. Render the lecture again; every render puts the inserted "
            "videos in place.")
    from realme.pipeline import inserts as INS
    if a.get("slide_mode") == "sparse" and INS.load(pdir):
        raise MediaError("Render again with the inserted video to use constant-rate slide segments.")
    master, srt, vtt, ch, report, placed = _join_master(
        pdir, manifest, seg_videos, a["name"], width=a["width"],
        height=a["height"], fps=a["fps"], log=log)
    report["voice"], report["is_draft"] = a.get("voice", ""), a.get("is_draft")
    # Rejoining uses the saved clips, regardless of today's server settings.
    report.update(saved_video_settings(a))
    report["reassembled"] = True
    (pdir / f"{a['name']}_verification.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    _write_cut_list(pdir, a["name"], manifest, master, placed,
                    width=a["width"], height=a["height"], fps=a["fps"],
                    layout=a.get("layout", ""), signalling=a.get("signalling", ""),
                    voice=a.get("voice", ""), encoding=a)
    log(report["verdict"])
    return {"master": master, "srt": srt, "vtt": vtt, "chapters": ch,
            "report": report}


def verify(master: Path, manifest: Manifest, extra_s: float = 0.0) -> dict:
    """Post-hoc check that the file on disk is what we claim it is.

    `extra_s` is what was inserted between the slides: the script knows
    nothing of an inserted video, so its length is added to what is expected.
    """
    info = probe(master)
    kinds = [s["codec_type"] for s in info["streams"]]
    actual = float(info["format"]["duration"])
    size = int(info["format"]["size"])
    bitrate = info["format"].get("bit_rate")
    # Container bitrate can be absent. In that case, bytes and duration
    # still establish a positive average without assuming a quality floor.
    positive_bitrate = (bitrate in (None, "", "N/A")
                        or (str(bitrate).isdecimal() and int(bitrate) > 0))
    expected = manifest.total_measured_s()
    if expected is not None:
        expected += extra_s
    drift = actual - (expected or 0.0)
    checks = {
        "has_video_stream": "video" in kinds,
        "has_audio_stream": "audio" in kinds,
        "has_subtitle_stream": "subtitle" in kinds,
        "duration_matches_script": expected is not None and abs(drift) < 1.0,
        "nonzero_bitrate": actual > 0 and size > 0 and positive_bitrate,
        "script_is_real": manifest.script_source != "placeholder",
    }
    hard = {k: v for k, v in checks.items() if k != "script_is_real"}
    return {
        "file": str(master), "actual_duration_s": round(actual, 2),
        "expected_duration_s": round(expected, 2) if expected else None,
        "drift_s": round(drift, 3),
        "size_mb": round(size / 1e6, 2),
        "streams": kinds, "script_source": manifest.script_source, "checks": checks,
        "verdict": ("PASS" if all(checks.values())
                    else "PASS (placeholder content)" if all(hard.values())
                    else "FAIL: " + ", ".join(k for k, v in checks.items() if not v)
                    # Say by how much, so the failure is a number, not a name.
                    + (f" (the video is {abs(drift):.1f}s "
                       f"{'longer' if drift > 0 else 'shorter'} than the "
                       f"script's measured audio)"
                       if not checks["duration_matches_script"]
                       and expected is not None else "")),
    }


def build_lecture(deck, outdir, writer, tts, *, style="", course_context="",
                  layout="slide_only", width=1920, height=1080, fps=30,
                  signalling="highlight", mode="natural", pause_scale=1.0,
                  fresh=False, check_audio=True, log=print):
    """
    One-shot convenience wrapper (used by the CLI). No approval gate.

    Passes on every `render` option the CLI exposes, `mode` included.
    """
    manifest, _ = write_script(deck, outdir, writer, style=style,
                               course_context=course_context, width=width, log=log)
    out = render(deck, outdir, manifest, tts, layout=layout, width=width,
                 height=height, fps=fps, signalling=signalling, mode=mode,
                 pause_scale=pause_scale, fresh=fresh,
                 check_audio=check_audio, log=log)
    out["manifest"] = Path(outdir) / "_work" / "manifest.json"
    return out
