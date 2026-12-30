"""Start a fresh Studio with reproducible, process-only CPU experiments."""
import argparse
import datetime
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import tempfile
import webbrowser

from realme.core import build
from realme.engines import cpp, rev, rev_build

APP = Path(__file__).resolve().parent
ROOT = APP.parent
FLAGS = """CP_PLAN CP_Q8_GROUP CP_Q8_DIRECT TALK_V_TIME V3_PANEL V3_BALANCE
V3_FUSE V3_REUSE V3_QUEUE V3_HALF VOCODER_POOL REALME_VECTOR_PCM REALME_REUSE_PROBE""".split()
# The first value of each list is the control.
OPTIONS = {key: ('0', '1') for key in FLAGS}
OPTIONS.update(CP_WIDTHS=('1', '2', '3'), V3_CB=('512', '256', '128', '64'),
               V3_BLOCKS=tuple(map(str, range(15, -1, -1))),
               V3_SEVEN=('off', 'direct', 'pack', 'ptr'),
               VOCODER_THREADS=tuple(map(str, range(65))))
PROFILES = {
    'control': {},
    'queue': dict(V3_QUEUE='1'),
    'wide': dict(V3_QUEUE='1', VOCODER_THREADS='12'),
    'pool': dict(V3_QUEUE='1', VOCODER_THREADS='12', VOCODER_POOL='1'),
    'group': dict(CP_Q8_GROUP='1'),
    'direct': dict(CP_Q8_DIRECT='1'),
    'both': dict(CP_Q8_GROUP='1', CP_Q8_DIRECT='1'),
    'cache': dict(TALK_V_TIME='1'),
    'plans': dict(CP_WIDTHS='2', CP_PLAN='1'),
}
# Preserve menu numbers. J through P inherit the complete D session.
pool = PROFILES['pool']
mix = dict(pool, **PROFILES['direct'], **PROFILES['cache'])
combined = dict(mix, **PROFILES['plans'])
PROFILES.update({
    'pool-direct': dict(pool, **PROFILES['direct']),
    'pool-cache': dict(pool, **PROFILES['cache']),
    'pool-plans': dict(pool, **PROFILES['plans']),
    'pool-direct-cache': mix,
    'pool-combined': combined,
    'pool-record': dict(combined, REALME_VECTOR_PCM='1', REALME_REUSE_PROBE='1'),
    'pool-eight': dict(pool, VOCODER_THREADS='8'),
    'cache-pcm': dict(PROFILES['cache'], REALME_VECTOR_PCM='1'),
    'cache-probe': dict(PROFILES['cache'], REALME_REUSE_PROBE='1'),
    'cache-record': dict(PROFILES['cache'], REALME_VECTOR_PCM='1', REALME_REUSE_PROBE='1'),
})


def full(key):
    return key if key.startswith('REALME_') else 'QWEN3_TTS_'+key


def settings(profile, threads, slots, changes):
    if not (1 <= threads <= 64 and 1 <= slots <= 16):
        raise ValueError('Use 1..64 model threads and 1..16 slots')
    options = {k: v[0] for k, v in OPTIONS.items()}
    options.update(PROFILES[profile])
    for entry in changes:
        key, _, value = entry.partition('=')
        key = key.removeprefix('QWEN3_TTS_')
        if key not in OPTIONS or value not in OPTIONS[key]:
            raise ValueError('Invalid option '+key+'. See --list.')
        options[key] = value
    if options['VOCODER_POOL'] == '1' and int(options['VOCODER_THREADS']) in (0, 1, threads):
        raise ValueError('Private pool needs 2..64 decoder threads and a different model width')
    mask = int(options['V3_BLOCKS'])
    seven = options['V3_SEVEN']
    if seven != 'off' and not mask & (4 if seven == 'ptr' else 6):
        raise ValueError('The selected blocks cannot run this seven-tap kernel')
    if not mask and (options['V3_CB'] != '512' or any(
            options[k] == '1' for k in ('V3_REUSE', 'V3_QUEUE', 'V3_HALF'))):
        raise ValueError('Choose at least one block for the requested experiment')
    result = {full(k): v for k, v in options.items()}
    result.update(REALME_ENGINE_THREADS=str(threads), REALME_RECORD_BATCH=str(slots),
                  REALME_RECORD_STREAM='1', QWEN3_TTS_DECODE_ASYNC='0',
                  QWEN3_TTS_CP_GRAPH_REUSE='1', QWEN3_TTS_V3_GENERIC='0',
                  QWEN3_TTS_VOCODER_BACKEND='cpu', QWEN3_TTS_VOCODER_Q8='0',
                  QWEN3_TTS_VOCODER_CODEBOOKS='16')
    return result


def check(home, config):
    directory = rev_build.library_directory(home)
    record = json.loads((directory/'build_info.json').read_text(encoding='utf-8'))
    active = json.loads((home/'local/engine_active.json').read_text(encoding='utf-8'))
    if (active != record.get('engine_build') or active.get('mode') != 'local_build'
            or active.get('host', {}).get('host') != platform.node()):
        raise ValueError('Missing or foreign build receipt')
    if not rev_build.libraries_match(directory, active):
        raise ValueError('DLL mismatch or incomplete engine receipt')
    if not cpp.integrated_ok():
        raise ValueError('Studio integrated source missing')
    with tempfile.TemporaryDirectory() as tmp:
        source = cpp.export_source(Path(tmp)/'source', log=lambda *_: None)
        if rev_build.source_identity(source) != active['source_sha256']:
            raise ValueError('Installed DLL predates or differs from Studio source')
        features = rev_build.source_features(source)
    for key in set(OPTIONS)-{'REALME_VECTOR_PCM', 'REALME_REUSE_PROBE'} | {'v3_seven_ptr'}:
        if not (features.get(key.lower()) and record.get(key.lower())):
            raise ValueError('Missing capability '+key)
    with rev.environment(config):
        choice = rev.selection(home)
    if choice['enabled'] & 6:
        raise ValueError('Global Q8 preparation or grouping in the saved CPU mask confounds this comparison')
    return dict(build_id=build.installed_id(ROOT), source_sha256=active['source_sha256'],
                dll_sha256=active['dll_sha256'], openmp=active['openmp'],
                cp_steps=choice['cp_steps'], cpu_mask=choice['enabled'],
                model_threads=choice['threads'], seed=os.getenv('QWEN3_TTS_SEED', 'default'))


def video_settings(mode=None, workers=None):
    # A-S originally used the spare-thread policy. Preserve those controls
    # and explicit REALME_EARLY_VIDEOS=0 from the S0/D0 launchers.
    policy = {'deferred': '0', 'overlap': '1', 'auto': 'auto',
              's0': 's0', 's2': 's2', 's3': 's3', 's4': 's4'}
    config = {'REALME_EARLY_VIDEOS': policy[mode] if mode else
              (os.environ.get('REALME_EARLY_VIDEOS', '').strip() or 'auto')}
    count = str(workers) if workers else os.environ.get('REALME_VIDEO_WORKERS', '').strip()
    if count:
        config['REALME_VIDEO_WORKERS'] = count
    return config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('profile', nargs='?', choices=PROFILES)
    p.add_argument('--set', action='append', default=[], metavar='NAME=VALUE')
    p.add_argument('--threads', type=int, default=6)
    p.add_argument('--slots', type=int, default=16)
    p.add_argument('--video-mode', type=str.lower,
                   choices=('auto', 'deferred', 'overlap', 's0', 's2', 's3', 's4'))
    p.add_argument('--video-workers', type=int, choices=range(1, 5))
    from realme.pipeline.compose import SLIDE_MODES, SparseSettings
    p.add_argument('--slide-mode', choices=SLIDE_MODES)
    p.add_argument('--sparse-crf', type=int, help='Sparse H.264 CRF (1-51, default 12)')
    p.add_argument('--sparse-keyframe-s', type=int, help='Even seconds from 2 to 60 (default 6)')
    mode = p.add_mutually_exclusive_group()
    for option in ('plan', 'check', 'list'):
        mode.add_argument('--'+option, action='store_true')
    a = p.parse_args()
    if a.sparse_crf is not None or a.sparse_keyframe_s is not None:
        if a.slide_mode != 'sparse':
            p.error('Sparse settings require --slide-mode sparse')
    if a.list:
        for key, values in OPTIONS.items():
            print(full(key), '0..64' if key == 'VOCODER_THREADS' else ' '.join(values))
        return 0
    profile = a.profile or ('cache-record' if a.slide_mode or a.video_mode in ('s0','s2','s3','s4') else 'control')
    if len(sys.argv) == 1:
        print('NUC trials, six model threads and 16 slots. Other settings use the control.')
        for i, (label, changes) in enumerate(PROFILES.items(), 1):
            print(f'{i:2} {chr(64+i)} {label}', ' '.join(k+'='+v for k,v in changes.items()))
        pick = input('Profile number (Enter exits) > ').strip()
        if not pick:
            return 0
        if pick not in map(str, range(1, len(PROFILES)+1)):
            p.error('Unknown profile number')
        profile = list(PROFILES)[int(pick)-1]
    try:
        config = settings(profile, a.threads, a.slots, a.set)
        if not a.plan:
            from realme.core.env import load
            load()
        video = video_settings(a.video_mode or ('s0' if a.slide_mode else None), a.video_workers)
        if a.slide_mode:
            video['REALME_SLIDE_MODE'] = a.slide_mode
        if a.slide_mode == 'sparse':
            sparse = SparseSettings.from_env(a.sparse_crf, a.sparse_keyframe_s)
            video['REALME_SPARSE_CRF'] = str(sparse.crf)
            video['REALME_SPARSE_KEYFRAME_S'] = str(sparse.keyframe_s)
        receipt = dict(profile=profile, requested=config, video=video)
        if not a.plan:
            home = rev.engine_home()
            receipt.update(check(home, config))
    except Exception as exc:
        p.error(str(exc)+' (check settings and rebuild locally if needed)')
    print(json.dumps(receipt, indent=2), flush=True)
    if a.plan or a.check:
        return 0
    with socket.socket() as client:
        client.settimeout(1)
        if client.connect_ex(('127.0.0.1', 8000)) == 0:
            p.error('Close the running Studio server before changing profiles')
    folder = home/'local/profile_runs'
    folder.mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now().astimezone()
    receipt['requested_at'] = now.isoformat()
    path = folder/(now.strftime('%Y%m%d_%H%M%S_%f')+'_'+profile+'.json')
    with path.open('x', encoding='utf-8') as f:
        json.dump(receipt, f, indent=2)
    print('Launch settings saved in', path, flush=True)
    webbrowser.open('http://127.0.0.1:8000')
    return subprocess.run([sys.executable, '-m', 'realme', 'studio'],
                          cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(APP), **config, **video)).returncode


if __name__ == '__main__':
    sys.exit(main())
