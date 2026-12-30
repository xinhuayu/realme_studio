"""Presentation-time access to sparse RealMe MP4s, including older untagged ones."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import json
from pathlib import Path

from realme.core.media import MediaError, probe, require, run


@dataclass(frozen=True)
class Timeline:
    tick: float
    pts: tuple[int, ...]
    keys: tuple[float, ...]
    end: float
    fps: int

    def covering(self, seconds):
        """The last picture presented at or before the target, including holds."""
        if seconds < 0 or seconds >= self.end:
            raise MediaError(f"Time {seconds:.6f}s lies outside the video")
        return self.pts[max(0, bisect_right(self.pts, seconds / self.tick + 1e-7) - 1)]

    def input_args(self, video, seconds):
        # Plain input -ss skips the active picture. Decode from the sync
        # sample and keep timestamps in the original stream's time base.
        # A tiny preroll also protects seeks just before a keyframe from
        # rounding onto it in the demuxer's time base.
        return ["-copyts", "-noaccurate_seek", "-ss", f"{max(0, seconds-.002):.6f}",
                "-i", str(video)]

    def copy(self, video, start, stop, out):
        """Copy complete slide ranges. Include each boundary packet exactly once."""
        # A rounded input seek can jump one GOP backwards. Use preroll and
        # trim on output. Stay just before the first picture (and its nearby
        # AAC packet) at both ends, well inside the preceding frame.
        a = 0.0 if start == self.keys[0] else start - .002
        limit = [] if stop == self.end else ["-to", f"{stop-.002:.6f}"]
        preroll = ["-ss", f"{a-.05:.6f}"] if a > .05 else []
        run([require("ffmpeg"), "-y", "-v", "error", "-copyts", *preroll,
             "-i", str(video), "-ss", f"{a:.6f}", *limit,
             "-map", "0:v:0", "-map", "0:a:0", "-c", "copy",
             "-avoid_negative_ts", "make_zero", "-movflags", "+faststart", str(out)],
            f"copy sparse range {start:.3f}-{stop:.3f}")

    def encode(self, video, start, end, out, fps, video_args, audio_args):
        """Cut inside a hold. Reconstruct a constant-rate editing timeline."""
        first = self.covering(start)
        # Clamp only the active picture to zero. Later PTS retain their
        # distance from the requested cut. Round up to avoid early cues.
        vf = (f"trim=start_pts={first},setpts=max(0\\,ceil(PTS-{start/self.tick:.8f})),"
              f"fps={fps}:round=up,tpad=stop_mode=clone:stop_duration=1")
        # Audio trims at the requested time, independently of video preroll.
        run([require("ffmpeg"), "-y", "-v", "error", *self.input_args(video, start),
             "-map", "0:v:0", "-map", "0:a:0", "-vf", vf,
             "-af", f"atrim=start={start:.9f},asetpts=PTS-STARTPTS",
             "-t", f"{end-start:.9f}", *video_args, *audio_args, str(out)],
            f"edit sparse range {start:.3f}-{end:.3f}")


def timeline(video: Path) -> Timeline | None:
    path = Path(video).resolve()
    stat = path.stat()
    return _index(path, stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=8)
def _index(path, size, modified):
    info = probe(path)
    v = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    if not v or v.get("codec_name") != "h264" or v.get("has_b_frames") != 0:
        return None
    if not all(v.get(k) for k in ("time_base", "duration_ts", "avg_frame_rate", "r_frame_rate")):
        return None
    if v["avg_frame_rate"] in ("0/0", "0/1") or v["r_frame_rate"] in ("0/0", "0/1"):
        return None
    if Fraction(v["avg_frame_rate"]) >= Fraction(v["r_frame_rate"]):
        return None
    tick = float(Fraction(v["time_base"]))
    data = run([require("ffprobe"), "-v", "error", "-select_streams", "v:0",
                "-show_entries", "packet=pts,flags", "-of", "json", str(path)],
               "index sparse pictures")
    packets = json.loads(data.stdout).get("packets", [])
    pts = tuple(int(p["pts"]) for p in packets if "pts" in p)
    if not pts or len(pts) != len(packets) or "K" not in packets[0]["flags"]:
        return None
    if any(a >= b for a,b in zip(pts, pts[1:])):
        return None
    if not any((b-a)*tick > 1.5/float(Fraction(v["r_frame_rate"])) for a,b in zip(pts, pts[1:])):
        return None
    keys = tuple(t*tick for p,t in zip(packets,pts) if "K" in p["flags"])
    rate = round(float(Fraction(v["r_frame_rate"])))
    return Timeline(tick, pts, keys, (pts[0]+int(v["duration_ts"]))*tick,
                    rate if 1 <= rate <= 60 else 30)
