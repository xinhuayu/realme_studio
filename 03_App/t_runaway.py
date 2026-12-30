#!/usr/bin/env python3
"""A take that runs on past its text is recorded again, then split; it is
never cached; the local adapter's limits and checks; the recorder's paths.
No engine or model."""
from __future__ import annotations
import io, os, struct, sys, tempfile, wave
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_ISO = tempfile.mkdtemp(prefix="t_runaway_")
os.environ["REALME_HOME"] = str(Path(_ISO) / "home")
from t_util import check, summary                          # noqa: E402
from realme.adapters import tts_qwen3_dll as DLL           # noqa: E402

def wav_bytes(seconds: float, rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(b"\0\x10\0\xf0" * int(rate * seconds / 2))
    return buf.getvalue()

print("the adapter's limits")
sentence = ("Before moving to the next slide, consider how the choice of a comparison group "
            "changes the interpretation of these estimates.")
slow = DLL.seconds_slow(sentence)
check(10 < slow < 20, "a 20-word sentence said slowly: about 15 s", slow)
check(not DLL.ran_on(sentence, 8.0), "an ordinary take is not a run-on")
check(DLL.ran_on(sentence, 327.7), "the 4096-frame take is")
cap = DLL.frame_cap(sentence, 4096)
check(cap * 0.08 > DLL.RUNAWAY_FACTOR * slow and cap < 4096,
      "the single-call limit stops a run-on beyond the point it is recognised", cap)
check(DLL.frame_cap("Thank you.", 4096) >= 12.5 * 2 * DLL.seconds_slow("Thank you.") + 40,
      "and leaves a short sentence room")
check(DLL.frame_cap(sentence, 300) == 300, "never above the caller's limit")
check(DLL.ran_on("这是一个关于统计方法的普通句子。", 30.0) and not DLL.ran_on("这是一个关于统计方法的普通句子。", 4.0),
      "sentences without spaces are measured by their characters")
os.environ[DLL.RUNAWAY_ENV] = "0"
check(not DLL.ran_on(sentence, 327.7) and DLL.frame_cap(sentence, 4096) == 4096, "REALME_RUNAWAY_CHECK=0 turns it off")
os.environ.pop(DLL.RUNAWAY_ENV)

print("\nStudio: said again, then split, never cached")
from realme.pipeline.speak import speak_segment            # noqa: E402
from realme.core.ledger import RenderLedger                # noqa: E402

class Talker:
    phoneme_syntax, is_voice_clone, is_placeholder = None, True, False
    speaks_languages = ()
    def __init__(self, runs_on):
        self.runs_on, self.said, self._ran = runs_on, [], None
    def voice_fingerprint(self): return "talker"
    def synthesize(self, text, out_wav, voice=None, pace=1.0, **kw):
        self.said.append(text)
        ran = self.runs_on(text, len(self.said))
        secs = 60.0 if ran else 1.0
        Path(out_wav).write_bytes(wav_bytes(min(secs, 0.2)))
        self._ran = secs if ran else None
        return Path(out_wav)
    def last_runaway(self):
        r, self._ran = self._ran, None
        return r

def render(engine, text, tag):
    wd = Path(_ISO) / tag; wd.mkdir(parents=True, exist_ok=True)
    led = RenderLedger(wd / "ledger.json")
    return speak_segment(text, engine, wd, 1, led), led

text = "The first slide introduces the main question that this whole lecture sets out to answer today."
once = Talker(lambda t, n: n == 1)
utts, led = render(once, text, "once")
check(once.said == [text, text] and [u.text for u in utts] == [text],
      "a run-on is said again; the second take ends and is kept", once.said)
check(len(led.state) == 1, "only the kept take is cached")

always_long = Talker(lambda t, n: t == text)
utts, led = render(always_long, text, "twice")
check(always_long.said[:2] == [text, text] and len(utts) > 1
      and " ".join(u.text for u in utts).split() == text.split(),
      "a second run-on is recorded as shorter calls with the same words", [u.text for u in utts])
check(len(led.state) == len(utts), "and only the pieces are cached")

stuck = Talker(lambda t, n: True)
utts, led = render(stuck, "Thank you.", "stuck")
check(len(stuck.said) == 2 and len(utts) == 1, "one that cannot be split is said twice, then kept", stuck.said)
check(not led.state and utts[0].faulty and any("ran on" in w for w in utts[0].warnings),
      "a retained run-on warns and has no cache entry")
render(stuck, "Thank you.", "stuck")
check(len(stuck.said) == 4, "another render tries again after a retained run-on")

quiet = Talker(lambda t, n: False)
utts, _ = render(quiet, text, "quiet")
check(quiet.said == [text] and len(utts) == 1, "an ordinary take is unchanged")

print("\na take the check rejects, again and again")
from realme.adapters.base import TakeRejected              # noqa: E402

class Faulty(Talker):
    """Raises as the local engine does; `playable` says whether samples exist."""
    playable = True
    def synthesize(self, text, out_wav, voice=None, pace=1.0, **kw):
        self.said.append(text)
        if self.runs_on(text, len(self.said)):
            raise TakeRejected("it starts with 5.3 s of silence",
                               pcm=b"\1\0" * 4800 if self.playable else None)
        Path(out_wav).write_bytes(wav_bytes(0.2))
        return Path(out_wav)

def attempt(engine, words, tag):
    """(utterances, ledger, error): an escaped error fails a check, not the suite."""
    try:
        return (*render(engine, words, tag), None)
    except Exception as e:
        return [], None, e

one = Faulty(lambda t, n: n == 1)
utts, led, err = attempt(one, text, "reject_once")
check(err is None and one.said == [text, text] and len(utts) == 1 and len(led.state) == 1,
      "a rejected take is said again; the good one is kept and cached", err)

whole = Faulty(lambda t, n: t == text)
utts, led, err = attempt(whole, text, "reject_twice")
check(err is None and whole.said[:2] == [text, text] and len(utts) > 1
      and " ".join(u.text for u in utts).split() == text.split() and len(led.state) == len(utts),
      "a second rejection is recorded as shorter calls with the same words", err)

never = Faulty(lambda t, n: True)
utts, led, err = attempt(never, "Thank you.", "reject_always")
check(err is None and len(never.said) == 2 and len(utts) == 1 and utts[0].duration_s > 0.1,
      "one that cannot be split does not stop the render", err)
check(err is None and any("Thank you." in w and "5.3 s of silence" in w for w in utts[0].warnings or []),
      "the warning names the sentence and the fault", err)
check(err is None and not led.state, "and the faulty take is not cached, so the next render tries again", err)

again = Faulty(lambda t, n: True)
utts, led, err = attempt(again, "Thank you. [[pause 1s]] Thank you.", "reject_repeat")
check(err is None and len(utts) == 2 and len({u.wav for u in utts}) == 2 and all(u.wav.is_file() for u in utts),
      "the same words kept twice on a slide are two files", err or [str(u.wav) for u in utts])

dead = Faulty(lambda t, n: True); dead.playable = False
utts, led, err = attempt(dead, "Thank you.", "reject_dead")
check(isinstance(err, TakeRejected) and len(dead.said) == 2,
      "with nothing playable it is said twice, then stops: no sentence goes missing", err)

same = Faulty(lambda t, n: True)
utts, led, err = attempt(same, "Thank you. Thank you.", "repeated_in_unit")
check(err is None and len(utts) == 2 and len(same.said) == 4 and not led.state,
      "identical sentences in one unit have independent retries", err)

class Silent(Talker):
    def synthesize(self, text, out_wav, **kw):
        self.said.append(text)
        raise TakeRejected("silent", pcm=bytes(48000))

silent = Silent(None)
utts, led, err = attempt(silent, "Thank you.", "silent")
check(isinstance(err, TakeRejected) and len(silent.said) == 2
      and not list((Path(_ISO) / "silent").glob("*.wav")),
      "a nonempty buffer of zeros cannot stand in for a sentence")

class SilentRunOn(Talker):
    def synthesize(self, text, out_wav, **kw):
        super().synthesize(text, out_wav, **kw)
        with wave.open(str(out_wav), "wb") as audio:
            audio.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            audio.writeframes(bytes(48000))
        return out_wav

silent = SilentRunOn(lambda t, n: True)
utts, led, err = attempt(silent, "Thank you.", "silent_long")
check(isinstance(err, TakeRejected) and len(silent.said) == 2
      and not list((Path(_ISO) / "silent_long").glob("*.wav")),
      "a legacy run-on containing only zeros cannot be retained")

quantity = "We estimated that the total was 50,800 deaths annually from these causes."
for mode in ("natural", "sentence"):
    wd = Path(_ISO) / mode
    wd.mkdir()
    voice = Faulty(lambda t, n: n <= 2)
    utts = speak_segment(quantity, voice, wd, 1, RenderLedger(wd / "ledger.json"), mode=mode)
    check(len(utts) > 1 and " ".join(u.text for u in utts) == quantity
          and sum("fifty thousand eight hundred" in t for t in voice.said[2:]) == 1,
          f"{mode} retry keeps a grouped quantity intact in captions and speech", voice.said)

print("\nthe recorder ahead")
import queue                                               # noqa: E402
from realme.pipeline import prerecord as PR                # noqa: E402
from types import SimpleNamespace as NS
wd = Path(_ISO) / "codes"
wd.mkdir()
codes = "ZIP code: 55455. PMID: 12345678. Grant number: 1234567."
manifest = NS(segments=[NS(segment_id=1, spoken_text=codes, prosody=NS(pace=1.0))])
voice = Talker(lambda t, n: False)
led = RenderLedger(wd / "ledger.json")
planned = PR.plan(manifest, voice, led, wd)
utts = speak_segment(codes, voice, wd, 1, led)
check(len(planned) == 3 and [t.text for t in planned] == voice.said
      and all(digits in t.text for t, digits in zip(planned, (
          "five five four five five", "one two three four five six seven eight",
          "one two three four five six seven")))
      and " ".join(u.text for u in utts) == codes and not PR.plan(manifest, voice, led, wd),
      "labels survive colons in planning, recording, captions and cache reuse", voice.said)
voice.cached_runaway = DLL.Qwen3DllTTS.cached_runaway
led.put(planned[0].key, utts[0].wav, 60.0)
check([t.key for t in PR.plan(manifest, voice, led, wd)] == [planned[0].key],
      "an older cached run-on is replanned without disturbing the other sentences")
voice.said.clear()
speak_segment(codes, voice, wd, 1, led)
check(voice.said == [planned[0].text] and not PR.plan(manifest, voice, led, wd),
      "render repairs just the stale take and caches the good replacement")
from realme.pipeline.speak import preview
preview_voice = Talker(lambda t, n: True)
preview_ledger = RenderLedger(wd / "preview.json")
heard = preview("Another example.", preview_voice, wd / "preview.wav",
                ledger=preview_ledger, workdir=wd)
check(heard["warnings"] and not preview_ledger.state, "preview does not publish a run-on")

from unittest.mock import patch
from realme.pipeline.speak import speed_trimmed, apply_timing
with patch.object(voice, "synthesize", wraps=voice.synthesize) as make:
    preview("Pace check.", voice, wd / "paced.wav", pace=1.2, ledger=preview_ledger, workdir=wd)
    check(make.call_args.kwargs.get("pace") == 1.2, "preview records at the pace in its cache key")
source = utts[0].wav
with patch("realme.core.media.retime") as stretch:
    def timed():
        return apply_timing(speed_trimmed(voice, 1.1), source, 1.0, workdir=wd,
                            ledger=led, take_key=planned[0].key)[0]
    old = timed()
    check(timed() == old and stretch.call_count == 1, "a good speed-adjusted copy is reused")
    stamp = source.stat().st_mtime_ns + 2_000_000_000
    os.utime(source, ns=(stamp, stamp))
    check(timed() != old and stretch.call_count == 2, "a replaced take gets a new speed-adjusted copy")

from realme.pipeline import lecture
for early in (False, True):
    video_ledger = RenderLedger(wd / f"video-{early}.json")
    jobs = [dict(at=i, slide=i+1, vk=key, args=(wd / f"video-{i}.mp4",), kwargs={})
            for i, key in enumerate((None, "video:good"))]
    videos = [None, None]
    with patch.object(lecture.compose, "render_segment", side_effect=lambda path: path), \
            patch.object(lecture, "duration_of", return_value=1.0):
        if early:
            encoder = lecture._EarlyVideos(1, log=lambda *_: None)
            for job in jobs:
                encoder.submit(job)
            encoder.finish(videos, video_ledger)
        else:
            lecture._make_slide_videos(jobs, videos, video_ledger, workers=1, log=lambda *_: None)
    check(all(videos) and list(video_ledger.state) == ["video:good"],
          f"both slides delivered but only the good recording cached (early={early})")
results = queue.Queue()
take = PR.Take(key="k1", path=Path(_ISO) / "pre" / "a.wav", text=text, pace=1.0, language=None)
PR._record(Talker(lambda t, n: True), take, results)
kind, key, _, extra = results.get_nowait()
check(kind == "error" and key == "k1" and "ran on past its text" in extra,
      "a run-on take is not kept; recorded again in order", (kind, extra))
PR._record(Talker(lambda t, n: False), take, results)
check(results.get_nowait()[0] == "done", "an ordinary one is kept")

class Batcher(Talker):
    def synthesize_batch(self, items, voice=None):
        self.marks = {}
        for t, o, p, lang in items:
            Path(o).parent.mkdir(parents=True, exist_ok=True)
            Path(o).write_bytes(wav_bytes(0.2))
            if "second" in t:
                self.marks[str(o)] = 60.0
        return [o for _, o, _, _ in items]
    def runaway_take(self, out_wav):
        return self.marks.pop(str(Path(out_wav)), None)

group = [PR.Take(key="b1", path=Path(_ISO) / "pre" / "b1.wav", text="The first one.", pace=1.0, language=None),
         PR.Take(key="b2", path=Path(_ISO) / "pre" / "b2.wav", text="The second one.", pace=1.0, language=None)]
PR._record_batch(Batcher(lambda t, n: False), group, results)
got = dict((k, kind) for kind, k, _, _ in [results.get_nowait(), results.get_nowait()])
check(got == {"b1": "done", "b2": "error"}, "in a pass, only the run-on is recorded again", got)
print("the take check (passes and streams)")
import numpy as np
rate = 24000
def speech(seconds, gaps=(), level=0.3):
    """A voiced signal with silent stretches (start, length) in seconds."""
    n = int(rate * seconds); k = np.arange(n)
    x = (level * np.sin(2 * np.pi * 180 * k / rate) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * k / rate))).astype(np.float32)
    for a, b in gaps:
        x[int(a * rate):int((a + b) * rate)] = 0
    return x
twelve = "We compare the observed results with the expected values and explain why."
check(DLL.take_problem(twelve, speech(4.5, [(0, 0.2), (2.0, 0.6), (4.3, 0.2)]), int(4.5 * rate), rate) is None,
      "an ordinary take with pauses passes")
check("too short" in (DLL.take_problem(twelve, speech(0.8), int(0.8 * rate), rate) or ""), "words skipped: too short")
check(DLL.take_problem("Yes.", speech(0.3), int(0.3 * rate), rate) is None, "a one-word sentence may be short")
check("mostly silent" in (DLL.take_problem(twelve, speech(4.5, [(0.5, 3.8)]), int(4.5 * rate), rate) or ""),
      "mostly silent")
check("in the middle" in (DLL.take_problem(twelve, speech(6.0, [(2.0, 2.5)]), int(6.0 * rate), rate) or ""),
      "a long stop inside")
# A greedy take without an enrolled voice began after 5.3 s of silence and passed.
nine = "The next slide shows the annual rate of change."
check("starts with 5.3 s of silence" in (DLL.take_problem(nine, speech(8.78, [(0, 5.3)]), int(8.78 * rate), rate) or ""),
      "a long silence before the first word")
check(DLL.take_problem(nine, speech(4.0, [(0, 1.0)]), int(4.0 * rate), rate) is None, "a short one is ordinary")
check("clipped" in (DLL.take_problem(twelve, np.clip(speech(4.5, level=3.0), -1, 1), int(4.5 * rate), rate) or ""),
      "clipped")
bad = speech(4.5); bad[100] = np.nan
check("invalid" in (DLL.take_problem(twelve, bad, len(bad), rate) or ""), "invalid samples")
check("ran on" in (DLL.take_problem(twelve, speech(40.0), int(40 * rate), rate) or ""), "the run-on, as before")
os.environ["REALME_TAKE_CHECK"] = "0"
check(DLL.take_problem(twelve, speech(0.8), int(0.8 * rate), rate) is None, "REALME_TAKE_CHECK=0: only the run-on")
check(DLL.take_problem(twelve, speech(40.0), int(40 * rate), rate) is not None, "which stays on")
del os.environ["REALME_TAKE_CHECK"]
import ctypes
buf = (ctypes.c_float * int(4.5 * rate))(*speech(4.5))
check(DLL.take_problem(twelve, ctypes.cast(buf, ctypes.POINTER(ctypes.c_float)), int(4.5 * rate), rate) is None,
      "samples straight from the engine (a ctypes pointer)")

audio = DLL.Audio(); audio.samples = ctypes.cast(buf, ctypes.POINTER(ctypes.c_float))
audio.n_samples, audio.sample_rate = len(buf), rate
held = DLL.rejected_take("a fault", audio)
del buf, audio                                 # the engine frees its samples
with wave.open(str(held.keep(Path(_ISO) / "held" / "a.wav"))) as w:
    check((w.getnframes(), w.getframerate()) == (int(4.5 * rate), rate) and "a fault" in str(held),
          "a rejected take can still be written after the engine frees it")
broken = (ctypes.c_float * 100)(*([float("nan")] * 100))
audio = DLL.Audio(); audio.samples = ctypes.cast(broken, ctypes.POINTER(ctypes.c_float))
audio.n_samples, audio.sample_rate = 100, rate
check(DLL.rejected_take("invalid", audio).pcm is None, "invalid samples are never kept")
for level in (0.0, 0.00005):
    muted = (ctypes.c_float * rate)(*([level] * rate))
    audio.samples, audio.n_samples = muted, rate
    check(DLL.rejected_take("silent", audio).pcm is None,
          f"zero audible frames at amplitude {level} cannot be kept")
check(DLL.take_problem("Yes.", np.zeros(100, dtype=np.float32), 100, rate) is not None,
      "very short silent buffers are also rejected")
raise SystemExit(summary())
