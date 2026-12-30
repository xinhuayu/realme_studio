# Studio CPU voice trials · December 28–29, 2026

For the automated A–P short comparison, close the Studio server and run
[`00_Windows\_Run_NUC_Voice_Sweep.bat`](../00_Windows/_Run_NUC_Voice_Sweep.bat).
See [the sweep protocol](VOICE_SWEEP.md) for controls, evidence and interpretation.

## Testing an installed Studio build

Run `00_Windows\_Run_Tests.bat --studio` for the tree check and ten
Studio suites covering the engine, pronunciation, retries, scheduling,
rendering and inserts. The total is 11. For just the number and retry
checks run `python 03_App/run_tests.py t_text t_runaway`.
Run the batch file without arguments for the full suite. Both write
`tests.log` in the Studio root. For machine-readable results use
`python 03_App/run_tests.py --studio --json`. Use individual suite names
in place of `--studio` for a narrower check.

These tests use synthetic inputs. They do not record a lecture or
establish that a user's local models load. Check the installed native
build separately. Media checks use Studio's FFmpeg and ffprobe lookup.
An unavailable dependency makes the affected suite exit 77. The runner
lists skipped suites separately and exits unsuccessfully until they run.

## S0 is the normal local voice configuration

Start Studio normally with `4_Start_Studio.bat`. The revised local voice
uses profile S's time-contiguous value cache, vector PCM16 conversion and
validated duration reuse. S0 delays video until audio is complete. The Q8_0
model, F16 tokenizer, FP32 CPU vocoder, predictor settings and take checks
are unchanged. Existing thread, slot and environment overrides still win.
Without tuning, Studio chooses one thread per physical core within its
limits and 16 slots on 32 GB or more, 8 on smaller machines. The memory
guard can reduce this count. The NUC benchmark used 6 threads and 16 slots.

After recording, Studio normally runs 1–4 FFmpeg jobs in parallel depending
on CPU count. Set `REALME_VIDEO_WORKERS=2`, `3` or `4` to choose the limit.
Reports include `video_workers` (worker limit capped by jobs, zero if all
cached), `videos_encoded` and `videos_during_recording`. Hosted voices keep
their original scheduling. Normal startup respects explicit overrides.

### Static slides and timed highlights

The ordinary S0 launch still uses `classic`. From the project root, use
`00_Windows\_Test_Voice_Profiles.bat --slide-mode events` for an isolated
Studio session (profile S, deferred video, 6 threads and 16 requested slots).
Use `--threads` and `--slots` for other machines. To keep the normal voice
settings, set `REALME_SLIDE_MODE` for the server process before starting
Studio. Remove the override to restore the default. All modes use the
same narration, captions, AAC settings and highlight definitions.

| Mode | Video work |
|---|---|
| classic | Loop the PNG at the project frame rate |
| cached | Fit the image once and repeat that frame before drawing highlights |
| events | Draw only near cue boundaries, then restore the constant frame rate before H.264 encoding |
| sparse | Store pictures near cue boundaries and at two-second intervals, with six-second keyframes and no B frames |

Sparse uses variable-frame-rate H.264. For example, run
`00_Windows\_Test_Voice_Profiles.bat --slide-mode sparse --sparse-crf 16 --sparse-keyframe-s 12`.
Append `--plan` to print the settings without starting Studio. CRF accepts
integers 1–51. Lower values favor detail. Keyframe spacing accepts even
seconds 2–60 to align with stored pictures. Longer gaps can shrink the file
and require more decoding after a seek. Each slide starts with a keyframe.
The original sparse settings remain CRF 12 and six seconds. Use
`REALME_SPARSE_CRF` and `REALME_SPARSE_KEYFRAME_S` with
`REALME_SLIDE_MODE=sparse` for a regular server session. Clear overrides
and restart for S0 with classic. The report and assembly save `sparse_crf`
and `sparse_keyframe_s`. Each pair has its own video cache entry.

Sparse remains experimental. It can change
file size, compression detail and seeking behavior. Prefer constant rate
for external editing until the intended player and editor are tested.
Integer rates of 1–60 fps and slide-only projects are supported. Composite
layouts, projects with inserts and fractional rates use classic. If adding
inserts to a completed sparse project, render the lecture again. The
video cache separates modes and preserves old classic keys. The report
records the effective `slide_mode`. Existing audio takes remain reusable.

For the long-interval playback trial, use
`00_Windows\_Test_Voice_Profiles.bat --slide-mode sparse --sparse-crf 12 --sparse-keyframe-s 24`.
Studio reads the picture covering the requested time, even between packets.
Split in auto mode to copy complete slides at sync points. A cut within a
hold needs re-encoding at the editing frame rate and can change the AAC.
Use the exported SRT beside each split. For sparse copies, `parts.json`
keeps the requested start, the selected source keyframe (`keyframe_s`)
and the source timestamp at output zero (`source_zero_s`). The last is the
keyframe time minus the first output picture's timestamp. Captions and
speech times in the split cut list use this measured offset. Split again
from the original master to correct older sidecars. Saved sparse render
settings follow the project through partial re-recording. The normal
launch stays S0/classic.

### Single-slide overlap trials

Close the Studio server between trials. The following start fresh sessions
with profile S, six model threads and 16 requested slots. Use `--threads`
and `--slots` to change these. Ordinary Studio startup still uses S0 and
the machine's own settings.

```bat
00_Windows\_Test_Voice_Profiles.bat --video-mode s0
00_Windows\_Test_Voice_Profiles.bat --video-mode s2
00_Windows\_Test_Voice_Profiles.bat --video-mode s3
00_Windows\_Test_Voice_Profiles.bat --video-mode s4
```

| Mode | While recording with the revised local voice |
|---|---|
| S0 | Defer all slide videos |
| S2 | One FFmpeg job, three requested encoder threads |
| S3 | One job, two requested encoder threads, one filter thread per pipeline |
| S4 | Same as S3 with below-normal FFmpeg process priority on Windows |

The FFmpeg thread arguments do not cap process-wide CPU usage. On other
systems S4 behaves like S3. After audio finishes, the active job keeps its
settings. Queued slides return to normal encoding, with any running job
counted against the total worker limit. Use `--video-workers 4` to request
four. The report gives the limit and number of jobs transferred. For
direct launches use `REALME_EARLY_VIDEOS=s2`, `s3` or `s4`. Remove the
override for ordinary S0. Test in fresh folders to avoid cached video.

The test launcher keeps A–S as controls with the previous spare-thread policy
unless overridden. Choose `--video-mode deferred` for S0 or D0. The workers
option controls the deferred pool. Local overlap uses its own spare CPU budget.

```bat
00_Windows\_Test_Voice_Profiles.bat cache-record --video-mode deferred --video-workers 4
00_Windows\_Test_Voice_Profiles.bat pool --video-mode deferred --video-workers 2
00_Windows\_Test_Voice_Profiles.bat control --video-mode auto
```

For the previous local defaults, set `QWEN3_TTS_TALK_V_TIME=0`,
`REALME_VECTOR_PCM=0`, `REALME_REUSE_PROBE=0` and
`REALME_EARLY_VIDEOS=auto` before starting Studio. Each voice switch
can be disabled independently. Close the server before changing profiles.
The control column below describes test option 1, not ordinary startup.

## Before updating another computer

1. Close Studio. Compare the actual installed source first. A build ID identifies a package but misses edits after extraction. ZIP dates are deliberately backdated. Check both the application and the exported engine source under `tools/realme-rev-qwen3-tts/source`, which the next rebuild replaces.
2. On the NUC the separate **NUC_Compare_1229** folder contains `Compare_Only.cmd`, `compare_studio.py`, reference hashes and instructions. Run the command outside RealMe. Keep its ZIP private. It contains a hash inventory and unmatched source files for review. Compare against the earlier XPS package, GitHub, the pre-merge XPS and the candidate. Investigate every skipped file, missing tracked file and unmatched change. Check the contents of new files before sharing. The tool ignores personal data directories and only inspects code in the designated source trees and known release files. It does not inspect other checkouts.
3. Bring independent fixes into the XPS source, add regression coverage and rebuild the owner ZIP. Preserve a separate local copy of the NUC code, current update archive and engine configuration before applying anything. Keep the prior model and generated files on that computer. **The existing updater overwrites matching files without a merge.**
4. Only after review, place the verified `RealMe_Update.zip` beside `00_Windows` on the NUC. Run `00_Windows\0_Update.bat` and then `00_Windows\_Rebuild_Voice_Engine.bat`. The DLLs are machine-specific. Do not copy XPS DLLs, weights, local settings, reference audio or keys. Run the check below before starting a recording.

## Launching a trial

Double-click `00_Windows\_Test_Voice_Profiles.bat`. Pick **1** for the NUC control. Each trial starts a fresh Studio server with six model threads, 16 requested streaming slots and CPU FP32 vocoder 3. The actual batch may shrink with available memory or remaining sentences. The profile uses the saved predictor count and CPU mask. It forces synchronous decoding, graph reuse, native tile selection, no Q8 vocoder, and no additional listening limit. Leave all other settings fixed, including voice, sampling, pace, language and seed. Do not run automatic tuning during a trial.

| Menu | Profile | Difference from control |
|---|---|---|
| 1 | control | Six decoder threads inherited from the model, cyclic rows |
| 2 | queue | Dynamic residual row queue, six decoder threads |
| 3 | wide | Queue and 12 decoder threads |
| 4 | pool | Same as wide with a private decoder pool |
| 5, 6, 7 | group, direct, both | Predictor Q8 grouping, direct packing or both |
| 8 | cache | Time-contiguous talker value cache |
| 9 | plans | Two predictor widths and CPU plan reuse |
| 10 · J | pool-direct | D plus direct Q8 activation packing |
| 11 · K | pool-cache | D plus time-contiguous talker values |
| 12 · L | pool-plans | D plus two predictor widths and CPU plan reuse |
| 13 · M | pool-direct-cache | D plus direct packing and talker layout |
| 14 · N | pool-combined | M plus two predictor widths and CPU plan reuse |
| 15 · O | pool-record | N plus vector PCM16 conversion and validated duration reuse |
| 16 · P | pool-eight | D with eight vocoder workers in the private pool |
| 17 · Q | cache-pcm | H plus vector PCM16 conversion |
| 18 · R | cache-probe | H plus validated duration reuse |
| 19 · S | cache-record | H plus both recording changes |

From a Command Prompt in the RealMe root, use the following examples. `--plan` prints the requested settings without loading models. `--check` verifies the host, DLL hashes, build capabilities, model file presence and source hash without starting Studio. Remove either flag to launch. The final override for each key wins.

```bat
00_Windows\_Test_Voice_Profiles.bat --list
00_Windows\_Test_Voice_Profiles.bat control --check
00_Windows\_Test_Voice_Profiles.bat queue --set VOCODER_THREADS=8 --plan
00_Windows\_Test_Voice_Profiles.bat pool --threads 4 --slots 16 --set VOCODER_THREADS=8 --check
00_Windows\_Test_Voice_Profiles.bat both --set V3_QUEUE=1 --set CP_Q8_DIRECT=0 --plan
00_Windows\_Test_Voice_Profiles.bat control --set V3_SEVEN=ptr --set V3_BLOCKS=4 --plan
```

Close the **server terminal** between profiles. The ordinary `4_Start_Studio.bat` restores normal startup, including any pre-existing shell or saved settings. No edits to `active.json` or `.env` are required. Twin Setup distinguishes settings that reach the local engine from ignored legacy settings. Its Automatic defaults action clears saved overrides beyond these experiments as well. It keeps shell overrides for the running session.

## All 18 experiment controls

For native settings, the launcher accepts the short names below or the full name with `QWEN3_TTS_` in front. Use the two `REALME_` names literally. A binary control uses 0 for the control and 1 to enable. Change one setting first, then test combinations.

| Option | Control | Alternatives and limits |
|---|---|---|
| CP_WIDTHS | 1 | 2 or 3 recent predictor batch widths, 64 MiB inactive payload budget |
| CP_PLAN | 0 | Reuse fixed predictor execution plans. Both predictor controls need batched attention and graph reuse |
| CP_Q8_GROUP | 0 | Group eligible predictor projections. Requires batched host Q8_0 columns |
| CP_Q8_DIRECT | 0 | Pack activations into the final tile after the kernel self-check. The launcher refuses global Q8 prep/group mask overrides |
| TALK_V_TIME | 0 | Host talker value layout. Key and predictor layout stay unchanged |
| V3_PANEL | 0 | Traverse FP32 convolution weights by output panel |
| V3_BALANCE | 0 | Consecutive six-row tiles for initial and residual convolutions |
| V3_FUSE | 0 | AVX2/FMA multi-tap tile for eligible narrow residual units |
| V3_CB | 512 | Channel limit of 256, 128 or 64 for selected blocks |
| V3_REUSE | 0 | Reuse residual scratch space |
| V3_BLOCKS | 15 | Decimal bit mask 1, 2, 4, 8 in block order. 6 selects the middle two. 0 selects none. Applies to CB, REUSE, SEVEN, QUEUE and HALF |
| V3_SEVEN | off | AVX2/FMA direct or pack in blocks 2 and 3, ptr in block 3 only. Selected products override panel, channel limit and fusion |
| V3_QUEUE | 0 | Claim residual chunks dynamically. Overrides balanced rows where selected |
| V3_HALF | 0 | Limit residual chunks to 48 rows instead of 96 |
| VOCODER_THREADS | 0 | Inherit model count or request 1–64 threads. Use --threads for model count and --slots for 1–16 sentences |
| VOCODER_POOL | 0 | Keep a private CPU pool for different decoder widths of at least two. Equal synchronous widths already share the model pool |
| REALME_VECTOR_PCM | 0 | Vectorize float-to-PCM16 conversion with widened arithmetic |
| REALME_REUSE_PROBE | 0 | Reuse validated duration after retiming |

The portable controls still depend on eligible graph shapes and CPU kernels. AVX2/FMA routes do not accelerate ARM. Check actual counters and fallback messages, especially groups, direct_nodes, seven_units, queue, worker counts and private pool attachment. Stage timing remains enabled in Studio. The job-history reader, full-codebook single retries, validated WAV publication, callback recovery and benchmark reference checks are correctness fixes and always apply.

**Build choice.** With OpenMP, the private pool retains GGML state while the runtime manages worker lifetime. To test persistent GGML worker threads separately, set `REALME_GGML_OPENMP=0` in a Command Prompt before calling the rebuild script in that same window. Reset to 1 and rebuild to restore OpenMP. This affects the entire engine. Repeat the control for each build.

## Evidence and next comparison for Claude Code

On the XPS, all 512 timed Q8 outputs and 32 warm-ups matched the short reference exactly. Neither Q8 switch won consistently. Residual units accounted for 72.6% of isolated decoder time. A faster block 3 inner loop did not improve the whole decoder. The last 15 pool comparisons matched 240 of 240 FP32 sample counts and hashes on four repeated texts. In the OpenMP round with the closest background load, total synthesis took 49.494 s at 4/4, 49.935 s at 4/8 with the queue, and 50.942 s with the pool added. These are short-stream observations, with no listening assessment or lecture speed claim.

On the NUC start with profiles 1 and 2, then 3 and 4. Compare 2 against 3 for width and 3 against 4 for the pool. Try 6/8 separately. Reverse the order on repetition. Before a long run, use the existing short reference procedure in `check_lecture_cpu.py` and the indexed sample hashes. Use `check_vocoder_blocks.py` to replay identical codes. Use `run_cpu_combinations.py` for factorial screens. Keep captures and embeddings private.

For a lecture use **Record every sentence again** on separate test copies. Preserve the original project. A profile launch writes a JSON request under `tools/realme-rev-qwen3-tts/local/profile_runs`. It records the build, DLL hashes, OpenMP mode, step count, CPU mask and requested options. It proves launch intent only. Keep the corresponding Studio log and verification report. Record actual slots, threads, competing work, retries, reused takes, voice synthesis time, vocoder time, total wall time, peak working set, audio duration, quality warnings and listening notes. A sampled lecture can vary with generation order. Use the fixed short inputs for numerical equivalence.

The detailed switch and test history is in [REALME_CHANGES.md](realme/engines/qwen3cpp_batch/REALME_CHANGES.md). XPS-only records are the December 28 CPU handoffs, XPS_Q8_BATCH_RESULTS, XPS_VOCODER, XPS_VOCODER_BLOCKS, XPS_SEVEN_TAP, XPS_WORKER_SCHEDULING, XPS_SPLIT_THREADS and XPS_VOCODER_POOL Markdown files in the development root. Raw logs and the consolidation inventory stay under `_review`.
