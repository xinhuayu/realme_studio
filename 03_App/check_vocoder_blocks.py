"""Windows CPU decoder replay for private 16-codebook fixtures.

Use the active Studio MSVC build. Only the test executable records audio or
per-node timings. Keep the inputs and output directory private.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import tempfile

from realme.engines import cpp, rev, rev_build

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "realme/engines/qwen3cpp_realme/src"
TESTS = HERE / "realme/engines/qwen3cpp_batch"
sha = rev_build.file_sha


def summarize_workers(folder, records, threads):
    """Check coverage and record finish spread separately from elapsed time."""
    with (folder / "workers.csv").open() as src, (folder / "scheduling.csv").open("w", newline="") as dst:
        workers = csv.DictReader(src)
        writer = csv.writer(dst)
        writer.writerow(("pass", "setting", "input", "op", "block", "span_ns", "start_spread_ns",
                         "mean_finish_gap_ns", "min_rows", "max_rows", "chunks", "cpu_changes"))
        for op in records:
            group = [next(workers, None) for _ in range(threads)]
            for i, item in enumerate(group):
                if (not item or int(item["worker"]) != i or any(item[k] != op[k]
                        for k in ("pass", "setting", "input", "op"))):
                    raise ValueError("Worker log incomplete or out of order")
            starts = [int(w["start_ns"]) for w in group]
            ends = [int(w["end_ns"]) for w in group]
            counts = [int(w["assigned"]) for w in group]
            if (max(ends) - min(starts) != int(op["span_ns"]) or
                    any(not 0 <= x <= y <= int(op["decode_ns"]) for x, y in zip(starts, ends))):
                raise ValueError("Invalid worker timing")
            if op["kind"] != "3":
                continue
            if min(counts) < 0 or sum(counts) != int(op["rows"]):
                raise ValueError("Incorrect residual row count")
            writer.writerow((op["pass"], op["setting"], op["input"], op["op"], op["block"],
                             op["span_ns"], max(starts) - min(starts), max(ends) - statistics.mean(ends),
                             min(counts), max(counts), sum(int(w["chunks"]) for w in group),
                             sum(int(w["changes"]) for w in group)))
        if next(workers, None) is not None:
            raise ValueError("Unexpected trailing workers")


def summarize(folder, plan, threads):
    with (folder / "ops.csv").open() as f:
        records = list(csv.DictReader(f))
    if len(records) != len(plan) * 68:
        raise ValueError("Incomplete timing log")
    if (folder / "workers.csv").is_file():  # Allow older captures without worker clocks.
        summarize_workers(folder, records, threads)
    results = []
    for p, setting in enumerate(plan):
        rows = records[68*p:68*(p+1)]
        result = dict(trial=p, setting=setting, warmup=int(p == 0), decoder=0.0, initial=0.0)
        for i in range(1, 5):
            for phase in ("first", "activation", "point", "output"):
                result[f"b{i}_{phase}"] = 0.0
            result[f"b{i}"] = result[f"b{i}_trans"] = result[f"b{i}_residual"] = 0.0
        for n, row in enumerate(rows):
            op = n % 17
            block = (op + 3) // 4
            if (int(row["pass"]) != p or row["setting"] != setting or int(row["op"]) != op
                    or int(row["input"]) != (0, 2, 3, 1)[n // 17] or int(row["threads"]) != threads
                    or int(row["block"]) != block or int(row["channels"]) != 1536 >> block):
                raise ValueError(f"Unexpected graph or settings in trial {p}, operation {n}")
            seconds = int(row["span_ns"]) / 1e9
            if op == 0:
                result["initial"] += seconds
                result["decoder"] += int(row["decode_ns"]) / 1e9
            else:
                result[f"b{block}"] += seconds
                part = "trans" if op % 4 == 1 else "residual"
                result[f"b{block}_{part}"] += seconds
                if part == "residual":
                    for phase in ("first", "activation", "point", "output"):
                        result[f"b{block}_{phase}"] += int(row[phase+"_ns"]) / 1e9
        result["other"] = result["decoder"] - result["initial"] - sum(result[f"b{i}"] for i in range(1, 5))
        if result["other"] < 0:
            raise ValueError("Overlapping node spans")
        results.append(result)
    with (folder / "passes.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=results[0].keys())
        w.writeheader()
        w.writerows(results)
    return {setting: {k: statistics.median(row[k] for row in results[1:] if row["setting"] == setting)
                      for k in results[0] if k not in ("trial", "setting", "warmup")}
            for setting in dict.fromkeys(plan[1:])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codes", type=Path, required=True, help="private directory of 0.i32 through 3.i32")
    parser.add_argument("--out", type=Path, required=True, help="new private directory")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--cp-steps", type=int, choices=range(1, 16), default=12,
                        help="match the predictor that created the fixtures (default 12)")
    parser.add_argument("--reference", type=Path, help="earlier report.json to check code, model and float hashes")
    parser.add_argument("cases", nargs="+", help="timed settings, PBF or PBF:CB:REUSE:BLOCKS, optionally +direct, +pack or +ptr, then ~q, ~h, ~qh and/or @decimal_cpu_mask. A 000 warmup is automatic")
    args = parser.parse_args()
    if not 1 <= args.threads <= 64:
        parser.error("use 1 to 64 threads")
    for setting in args.cases:
        if not re.fullmatch(r"[01]{3}(?::(?:64|128|256|512):[01]:(?:[0-9]|1[0-5]))?(?:\+(?:direct|pack|ptr))?(?:~(?:q|h|qh))?(?:@[1-9][0-9]{0,18})?", setting):
            parser.error(f"invalid setting {setting}")
    plan = ["000", *args.cases]
    home = rev.engine_home()
    dll = rev_build.library_directory(home)
    stage = dll.parent / "source"
    model = rev.find_models(home) / rev.MODEL_NAMES[1]
    kind, detail = cpp.find_compiler()
    if kind != "msvc" or not (stage / "ggml/build").is_dir():
        parser.error("build the CPU engine locally with MSVC first")
    for file in ("realme_vocoder3.inc", "audio_tokenizer_decoder.cpp"):
        if (SOURCE / file).read_text(encoding="utf-8") != (stage / "src" / file).read_text(encoding="utf-8"):
            parser.error("rebuild the engine after changing its source")
    env = {k: v for k, v in cpp.msvc_env(detail).items() if not k.upper().startswith("QWEN3_TTS_")}
    path = next(k for k in env if k.upper() == "PATH")
    env[path] = str(dll) + os.pathsep + env[path]
    env.update(QWEN3_TTS_THREADS=str(args.threads), QWEN3_TTS_BACKEND="cpu",
               QWEN3_TTS_FAST_SNAKE="1", QWEN3_TTS_VOCODER_F32="3",
               QWEN3_TTS_CP_STEPS=str(args.cp_steps), QWEN3_TTS_CP_FILL="mean",
               QWEN3_TTS_WEIGHT_MMAP="1", QWEN3_TTS_LOW_MEM="0", QWEN3_TTS_SGEMM="1",
               QWEN3_TTS_DECODE_ASYNC="0", QWEN3_TTS_VOCODER_LAZY="1")
    out = args.out.resolve()
    reference = json.loads(args.reference.read_text()) if args.reference else None
    report = dict(plan=plan, threads=args.threads, cp_steps=args.cp_steps, model=sha(model),
                  environment={k: v for k,v in env.items() if k.startswith("QWEN3_TTS_")},
                  libraries={p.name: sha(p) for p in dll.glob("ggml*.dll")},
                  codes={f"{i}.i32": sha(args.codes / f"{i}.i32") for i in range(4)},
                  source=sha(SOURCE / "realme_vocoder3.inc"), harness=sha(TESTS / "test_vocoder_blocks.cpp"))
    if reference is not None and any(reference[k] != report[k] for k in ("model", "codes", "cp_steps")):
        parser.error("fixture, predictor steps or tokenizer differs from reference")
    out.mkdir(parents=True)
    libs = [p for p in stage.rglob("*.lib") if p.stem in ("ggml", "ggml-cpu", "ggml-base", "audio_tokenizer_decoder")]
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        env.update(TMP=tmp, TEMP=tmp)
        subprocess.run([shutil.which("cl.exe", path=env[path]), "/nologo", "/EHsc", "/std:c++17", "/MD",
                        "/O2", "/DNDEBUG", "/D_CRT_SECURE_NO_WARNINGS", "/I"+str(SOURCE),
                        "/I"+str(stage/"ggml/include"), "/I"+str(stage/"ggml/src"),
                        TESTS / "test_vocoder_blocks.cpp", *libs], cwd=tmp, env=env, check=True)
        exe = Path(tmp) / "test_vocoder_blocks.exe"
        report["executable"] = sha(exe)
        subprocess.run([exe, model, args.codes.resolve(), out, *plan], cwd=tmp, env=env, check=True)
    report["outputs"] = {str(i): [(out / f"{i}.f32").stat().st_size // 4, sha(out / f"{i}.f32")] for i in range(4)}
    if reference is not None and reference["outputs"] != report["outputs"]:
        raise ValueError("Control audio differs from reference")
    if not (out / "workers.csv").is_file():
        raise ValueError("Missing worker log")
    report["worker_clock"] = "timestamps relative to each decode, CPU sampled at entry, chunk starts and exit"
    report["component_clock"] = "sum of chunk times on last-finishing worker per residual node"
    report["medians_seconds"] = summarize(out, plan, args.threads)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("PASS all replay samples matched the warmup" + (" and reference" if reference else ""))


if __name__ == "__main__":
    main()
