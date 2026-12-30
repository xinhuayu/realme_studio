"""Regression checks for suite accounting, bundled media tools and cut selection."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import run_tests
from realme.pipeline.split import KEYFRAME_WINDOW_S, snap_to_keyframe
from t_util import SKIP, check, media_ready, summary


def main():
    check({"t_text", "t_runaway"} <= set(run_tests.STUDIO),
          "the Studio release checks include pronunciation and retry coverage")
    with tempfile.TemporaryDirectory() as d:
        script = Path(d) / "probe.py"
        for code, expected in ((0, "pass"), (1, "fail"), (SKIP, "skip"), (2, "crash")):
            script.write_text(f"print('SKIP missing ffprobe' if {code} == 77 else 'fixture')\n"
                              f"raise SystemExit({code})\n", encoding="utf-8")
            result = run_tests.run("probe", script, io.StringIO())
            check(result["status"] == expected, f"exit {code} reported as {expected}")
            if code == SKIP:
                check(result["skip_reasons"] == ["missing ffprobe"], "skip reason retained")
                skipped = dict(result, name="t_inserts")
        output = io.StringIO()
        with patch.object(run_tests, "run", return_value=skipped), \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            rc = run_tests.main(["--json", "t_inserts"])
        report = json.loads(output.getvalue())
        check(rc == 1 and not report["ok"] and report["skipped"] == ["t_inserts"]
              and not report["passed"], "missing prerequisites prevent a green run")
    with patch("realme.core.media.find_binary", side_effect=["bundled", None]), \
            contextlib.redirect_stdout(io.StringIO()):
        missing = not media_ready()
    check(missing, "missing ffprobe detected")
    lo, hi = KEYFRAME_WINDOW_S
    keys = (0., 0.0625, 0.125, 0.125, 1., 2., 3., 2000.)
    times = [0.03125, 0.05, 0.8, -1., 5000., *keys]
    times += [k - edge + eps for k in keys for edge in (lo, hi) for eps in (-1e-10, 0, 1e-10)]
    for t in times:
        valid = [k for k in keys if lo <= k-t <= hi]
        if snap_to_keyframe(t, keys) != min(valid, key=lambda k: abs(k-t), default=None):
            raise AssertionError(f"changed cut at {t}")
    check(snap_to_keyframe(1., []) is None, "empty, tied and boundary cuts match linear scan")
    return summary()


if __name__ == "__main__":
    raise SystemExit(main())
