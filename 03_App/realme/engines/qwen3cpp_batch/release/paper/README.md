# Report

`realme-qwen3-tts-report.pdf`: *Running AI models locally on a small budget:
how software design made a cloned-voice lecture narrator practical on an
ordinary CPU* (Xinhua Yu, November 2026, revised December 30, 2026).

What limits Qwen3-TTS on a laptop processor without a GPU, which changes to
qwen3-tts.cpp were kept and which did not pay, and how a full 578-sentence
lecture recorded with this engine compares with a hosted voice.

The December revision adds a second lecture with 90 slides and 987 cues.
Sections 3.4 and 5.6–5.7 distinguish the recording time from the complete
render and report the separate encoding and caption checks. Table 5 is
the five-way comparison on the NUC. Each full configuration ran once.

`source/` rebuilds it: `report.md` is the text; `python figures.py` draws the
figures from the measurements written in it and in `stages.json`;
`python build_tex.py` writes `report.tex` with pandoc and compiles it with
pdflatex.
