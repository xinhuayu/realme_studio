"""Short A-S comparisons through the local Studio adapter, in fresh processes."""
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import platform
import random
import re
import socket
from statistics import median, geometric_mean
import subprocess
import sys
import time

from realme.core import env
from realme.core.media import require as require_program
from realme.engines import rev
from check_lecture_cpu import system_busy_seconds
from run_cpu_combinations import parse_stages
from voice_sweep_pass import CORPUS, require
import voice_profiles as vp

PASS = Path(__file__).with_name('voice_sweep_pass.py')
LABELS = dict(zip('ABCDEFGHIJKLMNOPQRS', vp.PROFILES, strict=True))
# Each entry gets these extra same-round comparisons in addition to A and D.
EXTRA = {'C':'B', 'G':'EF', 'J':'F', 'K':'H', 'L':'I', 'M':'JK', 'N':'M', 'O':'N',
         'Q':'HO', 'R':'HO', 'S':'HOQR'}


def schedule(letters, rounds, seed):
    """Spread A-D through every round. Reverse each pair to balance position."""
    require(set(letters) <= LABELS.keys(), 'Use profile letters A through S')
    others = sorted(set(letters)-set('ABCD'))
    rng = random.Random(seed)
    order = []
    for _ in range(0, rounds, 2):
        rng.shuffle(others)
        # Put a control at the reversal for recording trials. Keep historical A-P orders.
        stride = 3 if set(others).intersection('QRS') else 4
        block = ''.join(k+''.join(others[j::stride]) for j, k in enumerate('ABCD'[:stride]))
        block += 'ABCD'[stride:]
        order.extend([block, block[::-1]])
    return order[:rounds]


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2)+'\n', encoding='utf-8')
    tmp.replace(path)


def table(path, rows):
    if rows:
        with path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def observe(log, cfg, count):
    require(log.count('SWEEP_MEASURE') == log.count('SWEEP_END') == 1, 'Missing pass boundary')
    measured = log.split('SWEEP_MEASURE')[1].split('SWEEP_END')[0]
    threads = int(cfg['REALME_ENGINE_THREADS'])
    width = int(cfg[vp.full('VOCODER_THREADS')]) or threads
    require(set(re.findall(r'\[backend\] CPU threads: (\d+)', log)) == {str(threads)}, 'Model thread mismatch')
    workers = re.findall(r'vocoder CPU workers=(\d+)', measured)
    require(workers == [str(width)]*count, f'Unexpected vocoder workers {workers}')
    pool = re.findall(r'vocoder pool attached, capacity=(\d+)', log)
    require('pool unavailable' not in log and
            set(pool) == ({str(width)} if cfg[vp.full('VOCODER_POOL')] == '1' else set()), 'Pool mismatch')
    queues = re.findall(r'vocoder panel=.*? queue=(\d+)', measured)
    require(queues == [cfg[vp.full('V3_QUEUE')]]*count, 'Queue mismatch')
    stages = parse_stages(measured)
    result = dict(workers=width, queue=int(queues[0]), pool_attached=bool(pool))
    for stage in ('predictor_compute', 'talker_compute', 'vocoder', 'hand_back'):
        require(stages.get(stage, 0) > 0, 'Missing timing '+stage)
        result[stage+'_s'] = stages[stage]
    for field, key in [('groups','CP_Q8_GROUP'), ('direct_nodes','CP_Q8_DIRECT'),
                       ('time_v_layers','TALK_V_TIME'), ('plan_calls','CP_PLAN'),
                       ('returns',None), ('evictions',None)]:
        found = re.findall(r'\b'+field+r'=(\d+)', measured)
        require(len(found) == 1, 'Missing or duplicate counter '+field)
        result[field] = int(found[0])
        if key:
            require(bool(result[field]) == (cfg[vp.full(key)] == '1'), 'Inactive or unexpected '+key)
    frames = re.findall(r'(\d+) frame steps, (\d+) sentence frames', measured)
    require(len(frames) == 1 and '(12 graphs,' in measured, 'Unexpected predictor workload')
    result['frame_steps'], result['sentence_frames'] = map(int, frames[0])
    return result


def signatures(data, count):
    outputs = data['outputs']
    require([r['index'] for r in outputs] == list(range(count)) and data['peak_live'] == 16,
            'Incomplete recording')
    def sign(row):
        return [row['samples'], row['float_sha256'], row['pcm_sha256']]
    ref = [sign(o) for o in outputs[:4]]
    for i, row in enumerate(outputs):
        require(sign(row) == ref[i % 4], f'Repeated sentence changed at {i}')
    return dict(warm=sign(data['warm']['outputs'][0]), measured=ref)


def evaluate(folder, label, manifest, reference):
    data = read(folder/'pass.json')
    cfg = manifest['settings'][label]
    require(data['config'] == cfg and data['profile'] == LABELS[label], 'Wrong profile')
    ident = data['identity']
    for key, value in manifest['identity'].items():
        require(ident[key] == value, 'Changed '+key)
    obs = observe((folder/'native.log').read_text(errors='replace'), cfg, manifest['count'])
    audio = signatures(data, manifest['count'])
    expected = dict(audio=audio, identity=ident, frame_steps=obs['frame_steps'],
                    sentence_frames=obs['sentence_frames'])
    if reference is not None:
        for key in ('identity','frame_steps','sentence_frames'):
            require(expected[key] == reference[key], 'Mismatch against initial A in '+key)
        require(audio['warm'] == reference['audio']['warm'], 'Warm-up audio differs from initial A')
        for i, sig in enumerate(audio['measured']):
            for field, actual, wanted in zip(('samples','float','PCM'), sig, reference['audio']['measured'][i]):
                require(actual == wanted, f'{field} differs from initial A at sentence {i+1}')
    reused = sum(o['reused'] for o in data['outputs'])
    require(reused == manifest['count']*int(cfg['REALME_REUSE_PROBE']), 'Probe reuse mismatch')
    mem = data['memory']
    row = dict(label=label, profile=LABELS[label], wall_s=data['wall_s'], audio_s=data['audio_s'],
               load_s=data['load_s'], warm_s=data['warm']['wall_s'], process_s=data['process_s'],
               process_cores=data['process_cores'], other_cores=data['other_cores'],
               peak_working_MiB=mem['PeakWorkingSetSize']/2**20,
               peak_commit_MiB=mem['PeakPagefileUsage']/2**20, peak_slots=data['peak_live'],
               model_threads=ident['threads'], rtf=data['wall_s']/data['audio_s'],
               probe_reuses=reused, exact=manifest['count'], **obs)
    return row, expected


def compare(rows):
    index = {(r['round'],r['label']):r for r in rows}
    pairs = []
    for r in rows:
        label = r['label']
        for base in 'AD'+EXTRA.get(label,''):
            control = index.get((r['round'], base))
            if label == base or not control:
                continue
            diff = r['other_cores']-control['other_cores']
            pairs.append(dict(label=label, base=base, round=r['round'],
                              wall_ratio=r['wall_s']/control['wall_s'],
                              delta_s=r['wall_s']-control['wall_s'],
                              background_delta_cores=diff, load_gap=abs(diff) >= .5))
    return pairs


def report(out, rows):
    pairs = compare(rows)
    table(out/'passes.csv', rows)
    table(out/'pairs.csv', pairs)
    summary = []
    for label, base in sorted({(p['label'], p['base']) for p in pairs}):
        group = [p for p in pairs if (p['label'], p['base']) == (label, base)]
        ratios = [p['wall_ratio'] for p in group]
        selected = [r for r in rows if r['label'] == label and r['round'] in {p['round'] for p in group}]
        summary.append(dict(label=label, profile=LABELS[label], base=base, rounds=len(group),
                            median_s=round(median(r['wall_s'] for r in selected), 3),
                            paired_time_change_pct=round(100*(geometric_mean(ratios)-1), 3),
                            wins=sum(x < 1 for x in ratios),
                            load_gaps=sum(p['load_gap'] for p in group)))
    table(out/'summary.csv', summary)
    return summary


def prepare(args):
    order = schedule(args.profiles.upper(), args.rounds, args.seed)
    settings = {k:vp.settings(LABELS[k], args.threads, 16, []) for k in sorted(order[0])}
    return dict(order=order, count=args.sentences, corpus=CORPUS, seed=args.seed,
                settings=settings, temperature=0, max_tokens=220, slots=16,
                parameters=dict(top_k=50, top_p=1, repetition_penalty=1.05, language='en', pace=1),
                environment=dict(cache_grow=1, text_mmap=1, vocoder_lazy=1, take_check=1),
                omp={k:os.environ[k] for k in ('OMP_NUM_THREADS','OMP_THREAD_LIMIT','OMP_DYNAMIC',
                     'OMP_WAIT_POLICY','OMP_PROC_BIND','KMP_BLOCKTIME') if k in os.environ})


def idle_sample():
    start = time.perf_counter()
    cpu = system_busy_seconds()
    time.sleep(1)
    return (system_busy_seconds()-cpu)/(time.perf_counter()-start)


def run(out, manifest, threads):
    with socket.socket() as sock:
        sock.settimeout(2)
        if sock.connect_ex(('127.0.0.1',8000)) == 0:
            raise RuntimeError('Close the Studio server before starting the sweep')
    require_program('ffprobe')
    home = rev.engine_home()
    cfg = manifest['settings']['A']
    print('Checking the local build, enrolled voice and Q8 model files...', flush=True)
    receipt = vp.check(home, cfg)
    receipt.pop('seed', None)  # Greedy benchmark, independent of the Studio sampling seed.
    require(receipt['cp_steps'] == 12 and receipt['cpu_mask'] == 4097 and
            receipt['model_threads'] == threads, 'Expected 12 steps, enabled bits 4097 and requested threads')
    profile = env.data_home()/'profile'/'profile.json'
    ref = Path(read(profile).get('voice_reference') or '')
    require(ref.is_file(), 'Enroll the Studio voice first')

    def active():
        path = home/'local'/'active.json'
        return rev.sha(path) if path.exists() else None

    def models():
        directory = rev.selection(home)['models']
        return {key:rev.sha(directory/key) for key in rev.MODEL_NAMES}

    identity = dict(threads=threads, enabled=4097, mask=rev.MASK, steps=12,
                    dlls=receipt['dll_sha256'], models=models())
    manifest.update(host=platform.node(), logical_cores=os.cpu_count(), cpu=platform.processor(),
                    platform=platform.platform(), python=sys.version, identity=identity,
                    receipt=receipt, active_sha256=active(), reference_sha256=rev.sha(ref),
                    scripts={p.name: rev.sha(p) for p in (Path(__file__), PASS, Path(vp.__file__))})
    save(out/'manifest.json', manifest)
    rows, failed, reference = [], [], None
    for r, order in enumerate(manifest['order'], 1):
        for pos, label in enumerate(order, 1):
            folder = out/f'r{r:02}_{pos:02}_{label}'
            folder.mkdir()
            ambient = idle_sample()
            started_at = datetime.now().astimezone()
            print(f'{started_at:%H:%M:%S} {folder.name} {LABELS[label]}', flush=True)
            cmd = [sys.executable,'-u',str(PASS),str(folder),LABELS[label],str(threads),
                   str(manifest['count']),str(ref)]
            try:
                with (folder/'native.log').open('wb') as f:
                    subprocess.run(cmd, stdout=f, stderr=f, check=True, timeout=1800)
                row, signatures_a = evaluate(folder, label, manifest, reference)
                if reference is None:
                    require(label == 'A', 'Missing A')
                    reference = signatures_a
                    save(out/'reference.json', reference)
                rows.append(dict(round=r, position=pos, start=started_at.isoformat(),
                                 pre_pass_busy_cores=ambient, **row))
                report(out, rows)
                print(f'  Exact {row["exact"]}   {row["wall_s"]:.2f} s   '
                      f'other CPU {row["other_cores"]:.2f} cores', flush=True)
            except (ValueError, subprocess.SubprocessError) as exc:
                failed.append(dict(folder=folder.name, error=str(exc)))
                save(out/'failures.json', failed)
                print(f'  FAILED {exc}', flush=True)
                if reference is None:
                    raise
    require(active() == manifest['active_sha256'] and rev.sha(ref) == manifest['reference_sha256']
            and models() == identity['models'], 'Settings, voice or model files changed during sweep')
    require(not failed, 'One or more passes failed. See failures.json and native.log')
    summary = report(out, rows)
    for s in summary:
        if s['base'] in 'DHO':
            print(f'{s["label"]} vs {s["base"]}  {s["paired_time_change_pct"]:+.2f}% time  '
                  f'{s["wins"]}/{s["rounds"]} wins  {s["load_gaps"]} load gaps')
    return dict(status='PASS', passes=len(rows), exact=len(rows)*manifest['count'],
                warmups=len(rows), summary=summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rounds', type=int, choices=range(1, 11), default=2)
    p.add_argument('--profiles', default='ABCDEFGHIJKLMNOP', help='A-S available. Default A-P. A-D always run.')
    p.add_argument('--sentences', type=int, choices=(16, 32), default=16)
    p.add_argument('--threads', type=int, choices=(4,6), default=6)
    p.add_argument('--seed', type=int, default=20261229, help='Order seed only')
    p.add_argument('--plan', action='store_true', help='Show the schedule only')
    args = p.parse_args()
    manifest = prepare(args)
    print('Order:', *manifest['order'], flush=True)
    if args.plan:
        print(json.dumps(manifest, indent=2))
        return
    env.load()
    out = (rev.engine_home()/'local'/'voice_sweeps'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
    out.mkdir(parents=True)
    print('Private results:', out, flush=True)
    status = out/'status.json'
    save(status, dict(status='RUNNING'))
    started = time.monotonic()
    try:
        result = run(out, manifest, args.threads)
    except BaseException as exc:
        save(status, dict(status='FAILED', error=str(exc), elapsed=time.monotonic()-started))
        raise
    save(status, dict(**result, elapsed=time.monotonic()-started))
    print('PASS. Review summary.csv and pairs.csv in', out)


if __name__ == '__main__':
    main()
