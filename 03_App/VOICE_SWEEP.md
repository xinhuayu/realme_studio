# Short voice comparisons on the NUC · 29 December 2026

The question is how each change affects the time to record the same four sentences on the same computer. The [Studio menu](VOICE_ENGINE_TESTS.md) has 19 profiles. The default sweep preserves the original A–P run. No lecture or slide deck is opened.

## Installation and use

Use the owner RealMe_Update.zip made on the XPS. Check for local NUC edits since the previous release before replacing installed code. Close Studio's server terminal, place the ZIP in the NUC RealMe root, then run 00_Windows\0_Update.bat. This change is Python, launchers and documentation only. Reuse the NUC's December 29 native build if preflight agrees. If preflight reports stale source or a DLL mismatch, check the installation, rebuild locally with 00_Windows\_Rebuild_Voice_Engine.bat and repeat. Never transfer a DLL, voice or model from the XPS.

Double-click **00_Windows\_Run_NUC_Voice_Sweep.bat**. Keep Studio closed and the NUC plugged in, awake and otherwise idle. The default is 32 fresh processes, each with one warm-up sentence and 16 timed sentences. The second round runs in reverse order. The console prints the output folder and each completed pass. Allow time for a first speaker encoding and for the build check. The run can be stopped with Ctrl+C. A new invocation uses a fresh folder and reference. Keep incomplete trials separate.

For a custom comparison, open Command Prompt in the RealMe root. The following commands preview the schedule, repeat only the controls, repeat selected changes and exercise slot refilling, respectively.

```bat
00_Windows\_Run_NUC_Voice_Sweep.bat --plan
00_Windows\_Run_NUC_Voice_Sweep.bat --profiles ABCD --rounds 2
00_Windows\_Run_NUC_Voice_Sweep.bat --profiles HOQRS --rounds 2 --seed 20261229
00_Windows\_Run_NUC_Voice_Sweep.bat --profiles ABCDEFGHIJKLMNOPQRS --rounds 2
00_Windows\_Run_NUC_Voice_Sweep.bat --profiles JKLMNOP --rounds 4
00_Windows\_Run_NUC_Voice_Sweep.bat --profiles ILNO --rounds 2 --sentences 32
```

Use --threads 4 on the XPS. Default NUC settings are six model threads and 16 slots. Every subset includes A, B, C and D, recorded again in each round. Use --seed to change the order for another pair of rounds. Default order seed 20261229 gives AIFJBKNHCLMPDEGO and OGEDPMLCHNKBJFIA. A, B, C and D are spaced across the full round. The application launchers and saved settings are independent of the sweep. To open an interactive trial, close the prior Studio server and use _Test_Voice_Profiles.bat, then select a number from 1 to 19.

The HOQRS command runs ARQBSOCHD and DHCOSBQRA, with 288 timed sentences and 18 warm-ups. Whenever Q, R or S is requested, D occupies the turnaround so the new trials stay separated. H, Q, R and S all use the talker value layout, six inherited vocoder threads on the NUC, static scheduling and no private pool. O uses both recording changes with a different compute configuration. Compare S with O to evaluate the whole configuration. Compare Q and R with H to isolate each change. Compare S with Q and R to check each addition in the presence of the other.

## Comparisons for Claude Code

| Comparison | What changes |
|---|---|
| B vs A | Dynamic queue at six vocoder threads on NUC |
| C vs B | Increase the vocoder width to 12 |
| D vs C | Attach a private GGML pool at the same width |
| E, F, G vs A | Q8 grouping, direct packing, both |
| H, I vs A | Talker value layout, then a separate test of predictor plan and width reuse |
| J, K, L vs D | Direct packing, layout or plan and width reuse on top of D |
| M vs J or K | Incremental effect of adding the other matrix or layout change |
| N vs M | Plan and width reuse in combination |
| O vs N | Vector PCM conversion and duration reuse together |
| P vs D | Eight versus twelve vocoder workers with the queue and pool |
| Q, R, S vs H | Vector PCM16 conversion, validated duration reuse, then both |
| S vs Q or R | Add duration reuse or vector conversion to the other change |
| Q, R, S vs O | Compare complete configurations under the same workload |

Compare within a round first. A, D and the relevant intermediate profile are the comparison points in pairs.csv. I and L each change two related controls. O changes two recording operations together. O vs N alone cannot separate the recording changes. Q and R estimate them on H. The 16-sentence run drains after filling. Check the returns counter in a 32-sentence run before crediting a speed change to retained widths.

## What is measured

- The corpus is TEXTS[:4] from check_cache_growth.py in the original December 28 order, repeated four times or eight with --sentences 32. The manifest stores the text. All runs use English, pace 1, greedy temperature 0, 220 maximum tokens, 12 predictor steps with mean fill, enabled CPU bits 4097, the Q8 model and F16 tokenizer. The local Studio profile supplies the enrolled voice. No API is called.
- Each process loads the installed RealmeRevTTS, validates the speaker vector, warms up with the first sentence, then times one fresh stream. Model loading, embedding preparation, warm-up and the final WAV readback are outside wall_s. The measured interval includes Studio take checks, a float hash, PCM conversion, WAV publication and the duration callback. With O the callback receives the validated duration, otherwise it calls duration_of. The benchmark bypasses the browser, lecture scheduler, retiming and video generation.
- The native log separates predictor, talker, vocoder and callback times. The runner checks model thread logs, each vocoder worker count, queue, private pool attachment, kernel counters and plan calls. OpenMP manages worker lifetimes. Attachment alone cannot establish OS thread reuse. A missing requested path invalidates that pass. Throughput depends on the machine and active CPU kernels. No XPS timing should be substituted for a NUC measurement.
- The initial A supplies a new local reference. Sample counts and SHA-256 hashes of raw float32 and decoded PCM16 must match for each repeated text at its index. Warm-ups are compared separately. The runner checks slot fill, 24 kHz mono, durations, nonempty signal, frame counts, voice and build identities. Each failed pass retains its logs and any WAVs. Loss of the first reference aborts the run. Other failed comparisons are omitted from timing estimates and make the overall status FAILED. A PASS establishes reproducibility on these inputs. It cannot establish naturalness, pronunciation of numbers or equivalence under sampling.
- The one-second pre-pass busy sample measures system CPU use before launch. During recording, other_cores estimates system busy CPU seconds less the recording process CPU seconds, divided by wall seconds. This includes ffprobe child work and system activity. Timing resolution can produce small negative estimates. A difference of at least 0.5 logical cores flags a pair for inspection. This is a screening threshold. The summary retains all valid pairs. Recheck under comparable load before drawing a conclusion.
- Peak working set and peak process commit cover the entire child lifetime, including loading and warm-up. An uncached speaker encoding can raise the first peak. The 16 GB XPS and 64 GB NUC are separate environments. No artificial memory cap is applied.

## Evidence

Keep the timestamped folder under tools\realme-rev-qwen3-tts\local\voice_sweeps private. It contains cloned voice recordings. Return the evidence to the XPS private review folder for analysis. Exclude it from code releases.

| File | Use |
|---|---|
| status.json | Require PASS and all expected passes. RUNNING can also indicate interruption. |
| manifest.json, reference.json | Check host, scripts, model and DLL hashes, reference identity, corpus, order and settings. |
| passes.csv | Inspect elapsed and stage times, CPU load, peaks, audio duration, worker and kernel counters. |
| pairs.csv | Inspect same-round ratios and load flags. Ratios below one favor the tested profile. |
| summary.csv | Median seconds of the tested profile across paired rounds, geometric mean of paired time ratios expressed as percentage change, wins and load flags. Negative change means faster. |
| rNN_PP_X | Per-pass native.log, pass.json, warm and audio WAVs indexed from 000. Check failures.json for rejected passes. |

A default successful sweep has 512 measured takes and 32 warm-ups. Listen to the four different A clips before trusting their content. If any trial differs, compare that trial's matching indices with A. Repeat promising profiles in another order under similar background load before changing a default. No settings are promoted automatically.

The menu lives in voice_profiles.py. The controller in voice_sweep.py uses the same settings function. voice_sweep_pass.py instruments the unmodified Studio stream adapter in a fresh process. Run 03_App\run_tests.py t_voice_profiles t_lecture_cpu t_cpu_combinations t_rev_engine verify_tree with the RealMe Python environment after edits.
