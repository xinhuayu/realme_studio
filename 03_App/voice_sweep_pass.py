"""One isolated Studio recording pass. Run via voice_sweep.py."""
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import wave

from check_cache_growth import TEXTS, memory, file_sha
from check_lecture_cpu import system_busy_seconds
from realme.adapters.tts_qwen3_rev import RealmeRevTTS
from realme.core.media import duration_of
from realme.engines import rev_build
import voice_profiles as vp

CORPUS = TEXTS[:4]


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Recording(RealmeRevTTS):
    """Observe the original floats immediately before Studio writes its WAV."""
    def _write_wav(self, audio, out_wav):
        a = audio.contents
        require(a.sample_rate == 24000 and 0 < a.n_samples < 219*1920, 'Invalid or near-limit take')
        data = ctypes.string_at(a.samples, a.n_samples*4)
        self.take = dict(samples=a.n_samples, float_sha256=hashlib.sha256(data).hexdigest())
        super()._write_wav(audio, out_wav)


def record(voice, folder, count, slots):
    folder.mkdir()
    records = {}
    live = issued = 0

    def give():
        nonlocal live, issued
        if issued == count:
            return False
        i = issued
        issued += 1
        live = max(live, issued-len(records))
        return CORPUS[i % 4], folder/f'{i:03}.wav', 1., 'en'

    def done(item, problem, duration=None):
        require(not problem, f'{item[1].name}: {problem}')
        i = int(item[1].stem)
        require(0 <= i < issued and i not in records and voice.take, 'Invalid callback')
        reused = duration is not None
        require(reused == (os.environ['REALME_REUSE_PROBE'] == '1'), 'Probe reuse mismatch')
        if not reused:
            duration = duration_of(item[1])
        records[i] = dict(index=i, **voice.take, reused=reused, duration=duration)
        voice.take = None

    done.accepts_duration = True
    busy = system_busy_seconds()
    cpu = time.process_time()
    start = time.perf_counter()
    voice.synthesize_stream(give, done, slots)
    wall = time.perf_counter()-start
    cpu = time.process_time()-cpu
    other = (system_busy_seconds()-busy-cpu)/wall
    mem = memory()
    require(len(records) == count and live == min(slots, count), 'Incomplete stream or unfilled slots')
    outputs = [records[i] for i in range(count)]
    for row in outputs:
        with wave.open(str(folder/f'{row["index"]:03}.wav'), 'rb') as w:
            n = row['samples']
            require((w.getnchannels(), w.getframerate(), w.getsampwidth(), w.getnframes()) ==
                    (1, 24000, 2, n), 'Unexpected WAV format')
            pcm = w.readframes(n)
            require(len(pcm) == 2*n and any(pcm) and abs(row['duration']-n/24000) < 1/24000,
                    'Silent, truncated or mistimed output')
            row['pcm_sha256'] = hashlib.sha256(pcm).hexdigest()
    return dict(wall_s=wall, process_s=cpu, other_cores=other, process_cores=cpu/wall,
                peak_live=live, memory=mem, outputs=outputs, audio_s=sum(r['samples'] for r in outputs)/24000)


def run(folder, profile, threads, count, ref):
    for key in list(os.environ):
        if key.startswith('QWEN3_TTS_'):
            del os.environ[key]
    config = vp.settings(profile, threads, 16, [])
    os.environ.update(config, REALME_TAKE_CHECK='1', QWEN3_TTS_CACHE_GROW='1',
                      QWEN3_TTS_TEXT_MMAP='1', QWEN3_TTS_VOCODER_LAZY='1')
    voice = Recording(reference_wav=ref, temperature=0, top_k=50, top_p=1.,
                      repetition_penalty=1.05, max_tokens=220)
    try:
        start = time.perf_counter()
        voice.preflight()
        rev_build.check_loaded_pair(voice.library_directory)
        voice.warm_voice()
        buf, n = voice._embedding or (None, 0)
        require(n == 1024 and all(map(math.isfinite, buf[:n])) and any(buf[:n]), 'Invalid embedding')
        identity = dict(embedding=hashlib.sha256(ctypes.string_at(buf, 4096)).hexdigest(),
                        dlls={k:file_sha(voice.library_directory/k) for k in rev_build.DLLS},
                        models=voice._model_identities(), threads=voice.threads, steps=voice.cp_steps,
                        mask=voice.cpu_mask, enabled=voice.cpu_enabled)
        load_s = time.perf_counter()-start
        require(all(os.environ.get(k) == v for k, v in config.items()), 'Profile changed')
        print('SWEEP_WARM', file=sys.stderr, flush=True)
        warm = record(voice, folder/'warm', 1, 1)
        print('SWEEP_MEASURE', file=sys.stderr, flush=True)
        measured = record(voice, folder/'audio', count, 16)
        print('SWEEP_END', file=sys.stderr, flush=True)
        (folder/'pass.json').write_text(json.dumps(dict(identity=identity, profile=profile,
            config=config, engine=voice._engine_environment(), load_s=load_s, warm=warm,
            **measured), indent=2), encoding='utf-8')
    finally:
        voice.close()


if __name__ == '__main__':
    run(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5]))
