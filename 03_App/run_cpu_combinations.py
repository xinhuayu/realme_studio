"""Combinations of the CPU engine's switches, measured together, then confirmed.

Testing one switch at a time can miss a combination that helps: a switch that
does nothing at one width may help once another removes a different
bottleneck. This runs a full two-level factorial design over a few switches
(every combination, each repeated, in a shuffled order that is reversed for
the second repeat), checks that every combination gives the same audio,
estimates each switch's effect and each pair's interaction from all the runs,
and then confirms the fastest combination against the declared control in
alternating runs. Nothing in Studio or the engine is changed: the result is a
report. Only the rev profiles suggest a Studio configuration.

    python run_cpu_combinations.py                 (historical 15-step control)
    python run_cpu_combinations.py --kernels       (rev profile, greedy, individual and combined kernels)
    python run_cpu_combinations.py --vocoder-conv --current-slots 16 --sentences 16 --frames 220
    python run_cpu_combinations.py --predictor     (rev profile, greedy, width cache x CPU plan)
    python run_cpu_combinations.py --slots 4,8     (a 16 GB computer)
    python run_cpu_combinations.py --plan-only     (show the cases, run none)
    python run_cpu_combinations.py --home <tools>\\qwen3cpp   (the free clone; default: RealMe's own voice once built)
    python run_cpu_combinations.py --splits 6+0,6+2,5+1,5+2,4+2,6+6
                         (decoding beside the pass with other thread splits)
    python run_cpu_combinations.py --splits 6+0,6+gpu,4+0,4+gpu
                         (the vocoder on the GPU: an engine built with REALME_BUILD_VULKAN=1)

Every case is a fresh process running check_lecture_cpu.py (the same probe
harness as the NUC sweep), streaming the sentences with one untimed warm-up
pass. Greedy decoding, so every combination must give identical samples.

Switches (two levels each):
    cp_batch_attn   QWEN3_TTS_CP_BATCH_ATTN: the code predictor's attention
                    for all sentences in one set of operations (its graphs
                    then kept frame to frame unless QWEN3_TTS_CP_GRAPH_REUSE=0)
    decode_async    QWEN3_TTS_DECODE_ASYNC: finished sentences decoded beside
                    the pass, on the vocoder's own backend (QWEN3_TTS_DECODE_THREADS)
    attn_join       the talker's ordered attention gather (runtime option 4096)
    slots           sentences per pass, the two values of --slots

Thread splits (--splits): instead of the factorial, the fastest switches found
so far (cp_batch_attn and attn_join on, Studio's width) with the threads divided
differently between the transformers and the vocoder: "T+0" decodes in the
loop on T threads; "T+V" decodes beside the pass, the transformers on T threads
and the vocoder on V (6+6 on a six-core, twelve-thread processor puts the
vocoder on the hyperthreads). Compared with the first split, then confirmed.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ATTN_JOIN_BIT = 4096
FACTORS = ("cp_batch_attn", "decode_async", "attn_join", "slots")
STAGE_LINE = re.compile(r"\[realme\]\s+(\w+)\s+([0-9.]+) s\s+([0-9.]+)%")


def sha(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, value) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# ----------------------------------------------------------------- the plan
def cases(slots: tuple[int, int]) -> list[dict]:
    """Every combination of the four switches (16 cases)."""
    out = []
    for cp, dec, join, s in itertools.product((0, 1), (0, 1), (0, 1), slots):
        out.append(dict(cp_batch_attn=cp, decode_async=dec, attn_join=join, slots=s))
    return out


def quick_cases(width: int) -> list[dict]:
    """The two new switches, off and on, at one width (4 cases)."""
    return [dict(cp_batch_attn=cp, decode_async=dec, attn_join=0, slots=width)
            for cp, dec in itertools.product((0, 1), (0, 1))]


def split_cases(splits: str, width: int) -> list[dict]:
    """--splits "6+0,5+1": transformer threads + vocoder threads (0: in the loop)."""
    out = []
    for item in splits.split(","):
        t, v = item.strip().split("+")
        t = int(t)
        if v.lower() == "gpu":
            # The vocoder on the GPU beside the pass (an engine built with
            # REALME_BUILD_VULKAN=1): its samples differ slightly from the
            # CPU's, so it is compared with other GPU cases only.
            out.append(dict(cp_batch_attn=1, decode_async=1, attn_join=1, slots=width,
                            threads=t, decode_threads=0, vocoder="gpu"))
            continue
        v = int(v)
        assert 1 <= t <= 64 and 0 <= v <= 64, item
        out.append(dict(cp_batch_attn=1, decode_async=int(v > 0), attn_join=1, slots=width,
                        threads=t, decode_threads=v))
    return out


def quick_verdict(rows: list[dict]) -> tuple[bool, str]:
    failed = [key(r["case"]) for r in rows if r.get("error") or not r.get("seconds")]
    changed = [key(r["case"]) for r in rows if r.get("seconds") and not r.get("exact")]
    if failed:
        return False, "QUICK TEST FAILED: these cases did not finish: " + ", ".join(failed) + \
            ". Their .log files beside the result folders say why."
    if changed:
        return False, "QUICK TEST FAILED: audio differed in " + ", ".join(changed) + \
            "; keep the switches off and send the results folder for review."
    return True, ("QUICK TEST PASS: the new engine loads and records, and with each new switch "
                  "off or on every sentence's audio is identical.")


KERNELS = ("QWEN3_TTS_CP_Q8_GROUP", "QWEN3_TTS_CP_Q8_DIRECT", "QWEN3_TTS_TALK_V_TIME", "QWEN3_TTS_V3_PANEL")


CONV = ("QWEN3_TTS_V3_PANEL", "QWEN3_TTS_V3_BALANCE", "QWEN3_TTS_V3_FUSE")


def conv_cases(control: dict, portable=False) -> list[dict]:
    """Panel first, then balanced rows, then AVX2 tap fusion."""
    return [dict(control, conv=p+b+f) for p, b, f in itertools.product("01", "01", "0" if portable else "01")]


def kernel_cases(control: dict, factorial=False) -> list[dict]:
    """Bit order is predictor grouping, direct packing, talker V, vocoder panels."""
    matrix = (["".join(bits) for bits in itertools.product("01", repeat=4)] if factorial else
              ["0000", "1000", "0100", "0010", "0001", "1100", "1111"])
    return [dict(control, kernels=bits) for bits in matrix]


def kernel_evidence(text: str, bits: str, sentences: int) -> dict:
    """Last stream only. Streams follow one warm-up with the same corpus."""
    lines = re.findall(r"CPU kernels: groups=(\d+) direct_nodes=(\d+) time_v_layers=(\d+)", text)
    panels = re.findall(r"vocoder panel=([01])", text)
    if len(lines) != 2 or len(panels) != 2 * sentences:
        raise ValueError("missing or extra kernel evidence from warm-up or measured stream")
    for line in lines:
        counts = list(map(int, line))
        actual = "".join("1" if v else "0" for v in counts)
        if actual != bits[:3] or any(v != bits[3] for v in panels):
            raise ValueError(f"kernel activation differs from requested {bits}")
    return dict(groups=counts[0], direct_nodes=counts[1], time_v_layers=counts[2],
                panel_graphs=sum(map(int, panels[-sentences:])))


def conv_evidence(text: str, bits: str, sentences: int) -> dict:
    """Require all decoder graphs in both passes, with predictor experiments off."""
    kernel_evidence(text, "000"+bits[0], sentences)
    calls = re.findall(r"vocoder panel=([01]) balance=([01]) fused_units=(\d+)", text)
    if len(calls) != 2*sentences or any(
            p+b+str(int(int(n)>0)) != bits for p,b,n in calls):
        raise ValueError(f"missing or mismatched vocoder evidence for {bits}")
    return dict(graphs=sentences, fused_units=sum(int(n) for _,_,n in calls[-sentences:]))


def key(case: dict) -> str:
    k = (f"cp{case['cp_batch_attn']}_dec{case['decode_async']}"
         f"_join{case['attn_join']}_s{case['slots']}")
    if "threads" in case:
        k += f"_t{case['threads']}+" + ("gpu" if case.get("vocoder") == "gpu" else str(case["decode_threads"]))
    if "widths" in case:
        k += f"_w{case['widths']}_plan{case['plan']}"
    if "kernels" in case:
        k += "_k" + case["kernels"]
    if "conv" in case:
        k += "_v" + case["conv"]
    return k


def schedule(all_cases: list[dict], repeats: int, seed: int) -> list[tuple[int, dict]]:
    """(repeat, case) in run order: shuffled once, reversed every other repeat,
    so slow drift (heat, background work) does not favour one combination."""
    order = list(all_cases)
    random.Random(seed).shuffle(order)
    runs = []
    for r in range(repeats):
        runs += [(r, c) for c in (order if r % 2 == 0 else list(reversed(order)))]
    return runs


def environment(case: dict, base: dict, decode_threads: int) -> dict:
    env = dict(base)
    if "threads" in case:
        env["QWEN3_TTS_THREADS"] = str(case["threads"])
        decode_threads = case["decode_threads"] or decode_threads
    if case.get("vocoder") == "gpu":
        env["QWEN3_TTS_VOCODER_BACKEND"] = "gpu"
    else:
        env.pop("QWEN3_TTS_VOCODER_BACKEND", None)
    env["QWEN3_TTS_CP_BATCH_ATTN"] = str(case["cp_batch_attn"])
    env["QWEN3_TTS_DECODE_ASYNC"] = str(case["decode_async"])
    if case["decode_async"]:
        env["QWEN3_TTS_DECODE_THREADS"] = str(decode_threads)
    else:
        env.pop("QWEN3_TTS_DECODE_THREADS", None)
    if "widths" in case:
        env.update(QWEN3_TTS_CP_WIDTHS=str(case["widths"]), QWEN3_TTS_CP_PLAN=str(case["plan"]),
                   QWEN3_TTS_CP_GRAPH_REUSE="1")
    if "kernels" in case:
        env.update(zip(KERNELS, case["kernels"]))
    if "conv" in case:
        env.update(dict.fromkeys(KERNELS[:3], "0"))
        env.update(zip(CONV, case["conv"]))
    env["QWEN3_TTS_STAGE_TIMING"] = "1"
    return env


# ------------------------------------------------------------- the analysis
def effects(rows: list[dict], slots: tuple[int, int], *, kernels=False, conv=()) -> dict:
    """Main effects and two-way interactions on log time, from every exact
    run (a balanced factorial design: each estimate uses all runs). A ratio below 1
    means faster with the switch on (for slots: with the larger width)."""
    factors = conv or (KERNELS if kernels else FACTORS)
    def level(r, f):
        if conv:
            return r["case"]["conv"][conv.index(f)] == "1"
        if kernels:
            return r["case"]["kernels"][KERNELS.index(f)] == "1"
        return (r["case"][f] == slots[1]) if f == "slots" else bool(r["case"][f])
    good = [r for r in rows if r.get("exact") and r.get("seconds")]
    if not good:
        return {}
    logs = {id(r): math.log(r["seconds"]) for r in good}
    def contrast(sign):
        on = [logs[id(r)] for r in good if sign(r) > 0]
        off = [logs[id(r)] for r in good if sign(r) < 0]
        if not on or not off:
            return None
        return math.exp(statistics.mean(on) - statistics.mean(off))
    out = {"main": {}, "interaction": {}}
    for f in factors:
        out["main"][f] = contrast(lambda r, f=f: 1 if level(r, f) else -1)
    for a, b in itertools.combinations(factors, 2):
        # Time with the two at the same level over time with them at
        # different levels: 1, no interaction; below 1, the pair on together
        # is faster than their two effects alone predict; above 1, slower.
        out["interaction"][f"{a} x {b}"] = contrast(
            lambda r, a=a, b=b: 1 if level(r, a) == level(r, b) else -1)
    return out


def medians(rows: list[dict]) -> dict:
    by = {}
    for r in rows:
        if r.get("exact") and r.get("seconds"):
            by.setdefault(key(r["case"]), []).append(r["seconds"])
    return {k: statistics.median(v) for k, v in by.items()}


def best_case(rows: list[dict], all_cases: list[dict]) -> dict | None:
    m = medians(rows)
    ranked = sorted((m[key(c)], key(c), c) for c in all_cases if key(c) in m)
    return ranked[0][2] if ranked else None


def exactness(rows: list[dict], controls=None) -> None:
    """Compare each output with the first scheduled run of its declared control."""
    refs = {}
    for r in rows:
        group = r["case"].get("vocoder", "cpu")
        if controls is None or r["case"] == controls.get(group):
            refs.setdefault(group, r)
    for r in rows:
        ref = refs.get(r["case"].get("vocoder", "cpu"))
        if ref is None:
            r["exact"] = None  # shuffled control has yet to run
            continue
        r["exact"] = bool(ref.get("hashes") and not ref.get("error") and not r.get("error")
                          and r.get("hashes") == ref["hashes"]
                          and r.get("identity") == ref.get("identity"))


def confirmation(pairs: list[dict]) -> dict:
    """Best against the declared control, run alternately: each pair's ratio,
    and whether every pair favoured the best combination by at least 3%."""
    ratios = [p["best"] / p["current"] for p in pairs if
              all(isinstance(p.get(k), (int, float)) and math.isfinite(p[k]) and p[k] > 0
                  for k in ("best", "current"))]
    return dict(ratios=ratios,
                median_ratio=statistics.median(ratios) if ratios else None,
                complete=len(ratios) == len(pairs) > 0,
                confirmed=len(ratios) == len(pairs) > 0 and all(x < 0.97 for x in ratios))


# ---------------------------------------------------------------- the runs
def parse_stages(text: str) -> dict:
    return {m.group(1): float(m.group(2)) for m in STAGE_LINE.finditer(text)}


def run_case(case: dict, folder: Path, args, base_env: dict) -> dict:
    cmd = [sys.executable, str(HERE / "check_lecture_cpu.py"), "--home", str(args.home),
           "--embedding", str(args.embedding), "--out", str(folder),
           "--threads", str(case.get("threads", args.threads)), "--slots", str(case["slots"]),
           "--sentences", str(args.sentences), "--mode", "stream", "--warmup-pass",
           "--frames", str(getattr(args, "frames", 4096))]
    if getattr(args, "corpus_file", None):
        cmd += ["--corpus-file", str(args.corpus_file)]
    if args.library_dir:
        cmd += ["--library-dir", str(args.library_dir)]
    if args.model_dir:
        cmd += ["--model-dir", str(args.model_dir)]
    if "widths" in case:
        from realme.engines.rev import MASK
        cmd += ["--cpu-mask", str(MASK), "--cpu-enabled", str(args.enabled)]
    elif case["attn_join"]:
        cmd += ["--cpu-mask", str(ATTN_JOIN_BIT), "--cpu-enabled", str(ATTN_JOIN_BIT)]
    env = environment(case, base_env, args.decode_threads)
    started = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(HERE), env=env, capture_output=True, text=True)
    (folder.parent / (folder.name + ".log")).write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    row = dict(case=case, folder=str(folder), wall_seconds=time.perf_counter() - started,
               returncode=proc.returncode)
    result = folder / "result.json"
    if proc.returncode == 0 and result.is_file():
        from realme.engines.rev import MODEL_NAMES
        try:
            data = json.loads(result.read_text())
            outputs = data["outputs"]
            if (data["sentences_completed"] != args.sentences or
                    sorted(o["index"] for o in outputs) != list(range(args.sentences)) or
                    not all(o["corpus_index"] == o["index"] % len(data["corpus"]) and o["samples"] > 0
                            and re.fullmatch("[a-f0-9]{64}", o["sha256"]) for o in outputs) or
                    not all(re.fullmatch("[a-f0-9]{64}", data["model_hashes"][n]) for n in MODEL_NAMES) or
                    not math.isfinite(data["synthesis_seconds"]) or data["synthesis_seconds"] <= 0):
                raise ValueError("incomplete benchmark evidence")
            stats = re.findall(r"predictor reuse: returns=(\d+) evictions=(\d+) plan_calls=(\d+) peak_bytes=(\d+)", proc.stderr)
            if stats:
                row["predictor"] = dict(zip(("returns", "evictions", "plan_calls", "peak_bytes"), map(int, stats[-1])))
            builds = re.findall(r"(\d+) frame steps, (\d+) sentence frames|(\d+) graphs, (\d+) built in all", proc.stderr)
            if len(builds) >= 2 and builds[-2][0] and builds[-1][2]:
                row["stage_counts"] = dict(frame_steps=int(builds[-2][0]), sentence_frames=int(builds[-2][1]),
                                           graphs_per_step=int(builds[-1][2]), graphs_built=int(builds[-1][3]))
            if "widths" in case:
                counts = row.get("stage_counts", {})
                if (len(stats) < 2 or counts.get("graphs_per_step") != args.steps
                        or row["predictor"]["plan_calls"] != case["plan"] * args.steps * counts["frame_steps"]):
                    raise ValueError("missing telemetry or unexpected predictor steps or plan calls")
            if "kernels" in case:
                row["kernel_counts"] = kernel_evidence(proc.stderr, case["kernels"], args.sentences)
            if "conv" in case:
                row["conv_counts"] = conv_evidence(proc.stderr, case["conv"], args.sentences)
                if parse_stages(proc.stderr).get("vocoder", 0) <= 0:
                    raise ValueError("missing vocoder stage timing")
            row.update(seconds=data["synthesis_seconds"], rtf=data["real_time_factor"],
                       audio_seconds=data["audio_seconds"],
                       peak_private_gib=data["memory"].get("PeakPagefileUsage", 0) / 2**30,
                       hashes={str(o["index"]): [o["samples"], o["sha256"]] for o in outputs},
                       identity={k:data[k] for k in ("model_hashes","embedding_sha256","dll_sha256","corpus")},
                       stages=parse_stages(proc.stderr))
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            row["error"] = f"Invalid result: {exc}"
    else:
        row["error"] = (proc.stderr or proc.stdout)[-2000:]
    return row


def studio_setting(name: str) -> str:
    """A setting as Studio sees it: the environment, else its .env files
    (RealMeStudio/.env holds the NUC's REALME_RECORD_BATCH=16)."""
    if os.environ.get(name):
        return os.environ[name]
    try:
        sys.path.insert(0, str(HERE))
        from realme.core.env import candidates, parse
        for path in candidates():
            value = parse(path).get(name)
            if value:
                return value
    except Exception:
        pass
    return ""


def default_slots() -> tuple[int, int]:
    try:
        sys.path.insert(0, str(HERE))
        from realme.parbench import total_memory_gb
        total = total_memory_gb() or 16
    except Exception:
        total = 16
    return (8, 16) if total >= 32 else (4, 8)


def default_threads() -> int:
    from realme.engines.rev import default_threads as rev_threads
    return rev_threads()


def report_text(summary: dict) -> str:
    lines = [f"# CPU switch combinations: {summary['host']}", "",
             summary.get("profile", "Historical 15-step factorial"), "",
             f"Greedy decoding with {summary['threads']} threads and {summary['sentences']} sentences per case. "
             f"Slot counts {sorted({r['case']['slots'] for r in summary['runs']})}. Repeats = {summary['repeats']}.", ""]
    if "kernels" in summary.get("current", {}):
        lines += ["Kernel bit order is predictor Q8 grouping, direct Q8 packing, "
                  "time-contiguous talker V and F32 vocoder panels. 0000 is the control.", ""]
    if "conv" in summary.get("current", {}):
        lines += ["Vocoder bits select output panels, balanced rows and fused AVX2 taps. "
                  "000 is the control. All predictor experiments are off.", ""]
    limit = summary.get("frames")
    if limit:
        capped = sorted({k for r in summary["runs"] for k, (n, _) in (r.get("hashes") or {}).items()
                         if n >= (limit - 1) * 1920})
        if capped:
            lines.append("Output " + ", ".join(capped) + f" reached the {limit}-frame limit in at least one run. "
                         "Use complete sentences for timing decisions.")
    bad = [r for r in summary["runs"] if not r.get("exact")]
    lines.append(f"{len(summary['runs'])} runs, {len(bad)} failed or differed from their group control.")
    if bad:
        lines.append("Runs whose audio differed or failed (excluded): "
                     + ", ".join(key(r["case"]) + (" (failed)" if r.get("error") else "") for r in bad))
    lines += ["", "## Median seconds per combination", "", "| Combination | Median s | RTF |", "|---|---:|---:|"]
    m = summary["medians"]
    audio = next((r["audio_seconds"] for r in summary["runs"] if r.get("audio_seconds")), None)
    for k in sorted(m, key=m.get):
        lines.append(f"| {k} | {m[k]:.2f} | {m[k] / audio:.3f} |" if audio else f"| {k} | {m[k]:.2f} | |")
    if "conv" in summary.get("current", {}):
        lines += ["", "## Median vocoder time", "", "| Setting | Seconds |", "|---|---:|"]
        for k in sorted(m):
            times = [r["stages"]["vocoder"] for r in summary["runs"]
                     if r.get("exact") and r.get("phase") != "confirm" and key(r["case"]) == k]
            if times:
                lines.append(f"| {k} | {statistics.median(times):.3f} |")
    eff = summary.get("effects") or {}
    if eff:
        lines += ["", "## Effects (time ratio; below 1 is faster)", ""]
        for f, v in eff["main"].items():
            lines.append(f"- {f}: {v:.3f}" if v else f"- {f}: n/a")
        lines += ["", "Two-way interactions (1 is none; below 1 the pair helps more together):", ""]
        for f, v in eff["interaction"].items():
            lines.append(f"- {f}: {v:.3f}" if v else f"- {f}: n/a")
    if summary.get("status"):
        lines.append(f"\nResult is {summary['status']}.")
    if summary.get("best"):
        lines += ["", f"## Fastest combination: {key(summary['best'])}"]
    conf = summary.get("confirmation")
    if conf:
        lines += ["", f"Confirmation against the declared control ({key(summary['current'])}): ratios "
                  + ", ".join(f"{x:.3f}" for x in conf["ratios"])
                  + (" -- confirmed (every pair at least 3% faster)." if conf["confirmed"]
                     else " -- not confirmed; keep the current setting.")]
    if conf and conf.get("reason"):
        lines.append(conf["reason"])
    if summary.get("env_lines") and not summary.get("profile","").startswith("Historical"):
        lines += ["", "## Optional settings for replication", "",
                  "For a short Studio test set these variables before launch. Remove them to restore defaults.",
                  "", "```"] + summary["env_lines"] + ["```"]
    return "\n".join(lines) + "\n"


def env_lines(case: dict, decode_threads: int, rev: bool = False) -> list[str]:
    if "threads" in case:
        decode_threads = case["decode_threads"] or decode_threads
    if "widths" in case:
        switches = [f"{k}={v}" for k, v in zip(KERNELS, case.get("kernels", ""))]
        if "conv" in case:
            switches = [k+"=0" for k in KERNELS[:3]] + [f"{k}={v}" for k,v in zip(CONV,case["conv"])]
        return switches + ["QWEN3_TTS_DECODE_ASYNC=0", f"QWEN3_TTS_CP_WIDTHS={case['widths']}", f"QWEN3_TTS_CP_PLAN={case['plan']}",
                "QWEN3_TTS_CP_GRAPH_REUSE=1", f"REALME_RECORD_BATCH={case['slots']}"]
    lines = [f"QWEN3_TTS_CP_BATCH_ATTN={case['cp_batch_attn']}",
             f"QWEN3_TTS_DECODE_ASYNC={case['decode_async']}",
             f"REALME_RECORD_BATCH={case['slots']}"]
    if case["decode_async"]:
        lines.append(f"QWEN3_TTS_DECODE_THREADS={decode_threads}")
    if case["attn_join"]:
        lines.append("QWEN3_TTS_ATTN_JOIN=1")
        if rev:
            lines.append("# RealMe rev: its profile's option mask overrides this line; set "
                         '"enabled": 4097 in local/active.json instead')
    if case.get("vocoder") == "gpu":
        lines.append("QWEN3_TTS_VOCODER_BACKEND=gpu")
    if "threads" in case:
        lines.append(f"# threads: {case['threads']} ("
                     + ('"threads" in local/active.json' if rev else "QWEN3_TTS_THREADS") + ")")
    return lines


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--home", type=Path, help="engine home (default: realme-rev-qwen3-tts once built, else qwen3cpp)")
    p.add_argument("--library-dir", type=Path)
    p.add_argument("--model-dir", type=Path, help="folder with the Q8 model pair (default: the engine's own)")
    p.add_argument("--embedding", type=Path, help="voice embedding .f32 (default: the newest in the home)")
    p.add_argument("--threads", type=int)
    p.add_argument("--vocoder-conv", action="store_true", help="F32 convolution factorial, first four prompts cycled")
    p.add_argument("--conv-portable", action="store_true", help="four convolution cases without AVX2 tap fusion")
    p.add_argument("--kernels", action="store_true", help="rev CPU kernels, four single switches and combinations")
    p.add_argument("--kernel-factorial", action="store_true", help="all 16 kernel combinations")
    p.add_argument("--kernel-widths", type=int, choices=(1,2,3), default=1, help="fixed retained widths for kernel comparisons")
    p.add_argument("--kernel-plan", action="store_true", help="hold GGML plans on throughout kernel comparisons")
    p.add_argument("--predictor", action="store_true", help="rev profile, greedy, 1/2 widths x plan off/on")
    p.add_argument("--slots", default=None, help="two widths, e.g. 8,16 (default by memory)")
    p.add_argument("--sentences", type=int, default=16)
    p.add_argument("--long-corpus", action="store_true",
                   help="the harness's 12-entry corpus with four long lecture sentences; under greedy "
                        "decoding one of them never ends and runs to the frame limit alone")
    p.add_argument("--frames", type=int, default=1024,
                   help="per-sentence frame limit (1024 = 82 s); a sentence that reaches it is reported")
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--decode-threads", type=int, default=2)
    p.add_argument("--current-slots", type=int,
                   help="sentences per pass Studio uses now (default: REALME_RECORD_BATCH from Studio's .env, else 8)")
    p.add_argument("--confirm", type=int, default=3, help="best-vs-current pairs")
    p.add_argument("--seed", type=int, default=20261101)
    p.add_argument("--out", type=Path)
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--splits", help='thread splits instead of the factorial, e.g. "6+0,6+2,5+1,6+6" '
                   "(transformer threads + vocoder threads beside the pass; +0 decodes in the loop)")
    p.add_argument("--quick", action="store_true",
                   help="a short check that a new engine works: the two new switches off and on "
                        "(4 cases) at Studio's width, 4 sentences, once, identical audio required")
    a = p.parse_args(argv)
    a.kernels = a.kernels or a.kernel_factorial
    a.vocoder_conv = a.vocoder_conv or a.conv_portable
    if sum((a.kernels, a.predictor, a.vocoder_conv)) > 1:
        p.error("select --kernels, --predictor or --vocoder-conv")
    if a.vocoder_conv and (a.long_corpus or a.frames < 2):
        p.error("convolution comparisons use the short corpus and at least two frames")
    if not a.kernels and (a.kernel_plan or a.kernel_widths != 1):
        p.error("--kernel-plan and --kernel-widths require --kernels")
    if a.kernels and (a.frames < 2 or a.sentences < 2):
        p.error("kernel comparisons require at least two frames and sentences")
    rev_profile = a.kernels or a.predictor or a.vocoder_conv
    if a.current_slots is not None and not 1 <= a.current_slots <= 16:
        p.error("--current-slots must be 1..16")
    if a.repeats <= 0 or a.confirm < 0 or a.sentences <= 0 or a.frames <= 0:
        p.error("invalid counts")
    if rev_profile and (a.quick or a.splits or a.slots):
        p.error("rev profiles run at one fixed --current-slots value")
    if a.quick:
        a.repeats, a.confirm = 1, 0
        if "--sentences" not in (argv if argv is not None else sys.argv):
            a.sentences = 4
    slots = tuple(int(x) for x in a.slots.split(",")) if a.slots else default_slots()
    assert len(slots) == 2 and 0 < slots[0] < slots[1] <= 16, "--slots takes two widths, smaller first"
    # Historical 15-step control, every experimental factor off.
    # (--current-slots; else REALME_RECORD_BATCH; else 8 where 8 is tested).
    asked = a.current_slots or int(studio_setting("REALME_RECORD_BATCH") or 0)
    width = asked if asked in slots else (8 if 8 in slots else slots[0])
    if a.quick:
        width = asked if 0 < asked <= 16 else width
    current = dict(cp_batch_attn=0, decode_async=0, attn_join=0, slots=width)
    all_cases = quick_cases(width) if a.quick else cases(slots)
    if a.splits:
        all_cases = split_cases(a.splits, width)
        current = all_cases[0]
    steps = 15
    if rev_profile:
        from realme.engines import rev as engine
        a.home = a.home or engine.engine_home()
        override = studio_setting("REALME_ENGINE_THREADS")
        if a.threads is None and override.isdigit() and 1 <= int(override) <= 64:
            a.threads = int(override)
        config = engine.selection(a.home)
        steps, a.enabled = config["cp_steps"], config["enabled"]
        a.steps = steps
        a.model_dir = a.model_dir or config["models"]
        a.threads = a.threads if a.threads is not None else config["threads"]
        width = asked or engine.batch_default(a.home)
        if not 1 <= width <= 16:
            p.error("--current-slots must be 1..16")
        all_cases = [dict(cp_batch_attn=1, decode_async=0, attn_join=int(bool(a.enabled & ATTN_JOIN_BIT)),
                          slots=width, widths=w, plan=plan) for w in (1, 2) for plan in (0, 1)]
        if a.kernels:
            control = dict(all_cases[0], widths=a.kernel_widths, plan=int(a.kernel_plan))
            all_cases = kernel_cases(control, a.kernel_factorial)
        if a.vocoder_conv:
            all_cases = conv_cases(all_cases[0], a.conv_portable)
        current = all_cases[0]
    if a.threads is None:
        a.threads = default_threads()
    if not 1 <= a.threads <= 64:
        p.error("--threads must be 1..64")
    controls = {current.get("vocoder", "cpu"): current}
    for c in all_cases:
        controls.setdefault(c.get("vocoder", "cpu"), c)
    runs = schedule(all_cases, a.repeats, a.seed)
    if a.plan_only:
        print(json.dumps(dict(slots=sorted({c["slots"] for c in all_cases}), cp_steps=steps, threads=a.threads, cases=[key(c) for c in all_cases],
                              runs=[(r, key(c)) for r, c in runs], current=key(current)), indent=2))
        return 0
    sys.path.insert(0, str(HERE))
    from realme.engines.cpp import cpp_home
    from realme.engines.rev import cpu_settings
    # RealMe's own voice (tools/realme-rev-qwen3-tts) once Studio has built
    # it; otherwise the free local clone (qwen3cpp).
    from realme.engines.rev import engine_home
    built = engine_home() if (engine_home() / "local" / "engine_active.json").is_file() else None
    a.home = (a.home or built or cpp_home()).resolve()
    if "onedrive" in [x.lower() for x in a.home.parts]:
        raise ValueError("Use the local engine folder, not a OneDrive copy")
    rev = (a.home / "local" / "engine_active.json").is_file() or (a.home / "local" / "active.json").is_file()
    if rev:
        # RealMe rev (tools/realme-rev-qwen3-tts): its selected DLL folder, the
        # converted model pair beside it, the voice embeddings of qwen3cpp.
        from realme.engines.rev_build import library_directory
        from realme.engines.rev import find_models
        a.library_dir = a.library_dir or library_directory(a.home)
        a.model_dir = a.model_dir or find_models(a.home)
    lib = (a.library_dir or a.home / "build")
    # The switches are read from the environment, so an engine without them
    # would run every case the same; its library must name them.
    dll = next((lib / n for n in ("qwen3tts.dll", "libqwen3tts.so", "libqwen3tts.dylib") if (lib / n).is_file()), None)
    if dll is None:
        raise FileNotFoundError(f"No engine library in {lib}")
    blob = dll.read_bytes()
    if b"QWEN3_TTS_CP_BATCH_ATTN" not in blob or b"QWEN3_TTS_DECODE_ASYNC" not in blob:
        raise RuntimeError(f"Rebuild the voice engine first: {dll} predates these switches")
    if a.vocoder_conv and any(k.encode() not in blob for k in CONV):
        raise RuntimeError("Rebuild the revised engine for convolution tests")
    if a.kernels and any(k.encode() not in blob for k in KERNELS):
        raise RuntimeError("Rebuild the revised engine for the CPU kernel experiments")
    if rev_profile and any(k not in blob for k in (b"QWEN3_TTS_CP_WIDTHS", b"QWEN3_TTS_CP_PLAN")):
        raise RuntimeError("Rebuild the revised engine for predictor experiments")
    if a.embedding is None:
        # The voice's own cache first, then the previous engine's.
        folders = [a.home / "embeddings"] + ([a.home.parent / "qwen3cpp" / "embeddings"] if rev else [])
        found = sorted((q for f in folders for q in f.glob("*.f32")), key=lambda q: q.stat().st_mtime)
        found = [q for q in found if q.stat().st_size == 4096]
        if not found:
            raise FileNotFoundError("No voice embedding yet: preview a sentence in your voice in the Studio once, or pass --embedding")
        a.embedding = found[-1]
    out = a.out.resolve() if a.out else a.home / "results" / ("combinations_" + time.strftime("%Y%m%d_%H%M%S"))
    for name in ("embedding", "library_dir", "model_dir"):
        if getattr(a, name):
            setattr(a, name, getattr(a, name).resolve())
    out.mkdir(parents=True, exist_ok=False)
    # The NUC sweep's short sentences (eight, cycled): every one ends by
    # itself under greedy decoding, so a case measures passes, not one
    # sentence running on alone to the frame limit.
    a.corpus_file = None
    if not a.long_corpus:
        from check_cache_growth import TEXTS
        a.corpus_file = out / "corpus.json"
        a.corpus_file.write_text(json.dumps(TEXTS[:4] if a.vocoder_conv else TEXTS[:8], indent=2), encoding="utf-8")
    base = {k: v for k, v in os.environ.items() if not k.startswith("QWEN3_TTS_")}
    base.update({k: v for k, v in cpu_settings(a.threads, cp_steps=steps).items() if v is not None})
    summary = dict(status="running", host=platform.node(), threads=a.threads, slots=sorted({c["slots"] for c in all_cases}), frames=a.frames,
                   sentences=a.sentences, repeats=a.repeats, decode_threads=a.decode_threads,
                   dll_sha256=sha(dll),
                   embedding_sha256=sha(a.embedding), runner_sha256=sha(__file__),
                   schedule_seed=a.seed, requested_pairs=a.confirm,
                   profile=(f"Rev CPU profile, {steps} steps, mask enabled {a.enabled}, greedy, synchronous decoder"
                            if rev_profile else "Historical 15-step control, greedy"),
                   controls=controls, cp_steps=steps, current=current, runs=[], started=time.strftime("%Y-%m-%d %H:%M:%S"))
    dump(out / "summary.json", summary)
    total = len(runs) + 2 * a.confirm
    for i, (r, case) in enumerate(runs, 1):
        folder = out / f"{i:03d}_r{r}_{key(case)}"
        row = run_case(case, folder, a, base)
        row["repeat"] = r
        summary["runs"].append(row)
        exactness(summary["runs"], controls)
        print(f"[{i}/{total}] {key(case)}: "
              + (f"{row['seconds']:.1f} s" if row.get("seconds") else "FAILED"), flush=True)
        dump(out / "summary.json", summary)
    summary["medians"] = medians(summary["runs"])
    complete = all(r.get("exact") for r in summary["runs"])
    balanced = a.vocoder_conv or a.kernel_factorial or not (a.splits or rev_profile or a.quick)
    conv = (CONV[:2] if a.conv_portable else CONV) if a.vocoder_conv else ()
    summary["effects"] = effects(summary["runs"], slots, kernels=a.kernel_factorial,
                                 conv=conv) if complete and balanced else {}
    comparable = [c for c in all_cases if c.get("vocoder", "cpu") == current.get("vocoder", "cpu")]
    best = best_case(summary["runs"], comparable) if complete else None
    summary["best"] = best
    pairs = []
    if best and key(best) != key(current) and a.confirm > 0:
        for j in range(a.confirm):
            pair = {}
            for which, case in (("current", current), ("best", best)) if j % 2 == 0 else \
                    (("best", best), ("current", current)):
                folder = out / f"confirm{j}_{which}_{key(case)}"
                row = run_case(case, folder, a, base)
                row.update(phase="confirm", which=which)
                summary["runs"].append(row)
                exactness(summary["runs"], controls)
                pair[which] = row.get("seconds") if row.get("exact") else None
                print(f"[confirm {j + 1}/{a.confirm}] {which} {key(case)}: "
                      + (f"{row['seconds']:.1f} s" if row.get("seconds") else "FAILED"), flush=True)
            pairs.append(pair)
        summary["pairs"] = pairs
        summary["confirmation"] = confirmation(pairs)
        # A width-cache win requires a return to a retained width. Tiny
        # smoke tests can exercise the switch without ever using the cache.
        if rev_profile and any(n >= (a.frames - 1) * 1920 for r in summary["runs"]
                               for n, _ in (r.get("hashes") or {}).values()):
            summary["confirmation"].update(confirmed=False, reason="frame-limited output")
        if a.predictor and best.get("widths", 1) > 1 and not all(r["predictor"]["returns"] > 0
                for r in summary["runs"] if r["case"] == best and r.get("exact")):
            summary["confirmation"].update(confirmed=False, reason="no width reuse in at least one pass")
        if rev_profile and summary["confirmation"]["confirmed"]:
            summary["env_lines"] = env_lines(best, a.decode_threads, rev)
    ok = all(r.get("exact") for r in summary["runs"])
    summary["status"] = ("incomplete" if any(r.get("error") for r in summary["runs"]) else
                         "mismatch" if not ok else "confirmed" if summary.get("confirmation", {}).get("confirmed")
                         else "unconfirmed")
    summary["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    text = report_text(summary)
    if a.quick:
        ok, verdict = quick_verdict(summary["runs"])
        summary["quick_verdict"] = verdict
        text += "\n## Quick test\n\n" + verdict + \
            "\nTimings from four sentences run once are not a speed result.\n"
    dump(out / "summary.json", summary)
    (out / "REPORT.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"Results: {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
