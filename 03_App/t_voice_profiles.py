"""Model-free tests for the session launcher and the separate NUC comparison kit."""
import json
import os
from pathlib import Path
import tempfile
import zipfile
from unittest.mock import patch

import compare_studio as compare
import voice_profiles as vp
import voice_sweep as sweep
from t_rev_engine import tree, RealmeRevTTS, rev


def test_sweep():
    from types import SimpleNamespace
    args = SimpleNamespace(profiles='EFGHIJKLMNOP', threads=6, rounds=4, seed=21, sentences=16)
    plan = sweep.prepare(args)
    a,b,c,d = plan['order']
    assert b == a[::-1] and d == c[::-1] and a != c and a.startswith('A')
    assert all(sorted(s) == list('ABCDEFGHIJKLMNOP') for s in plan['order'])
    assert sweep.schedule('P', 2, 21) == ['APBCD','DCBPA']
    assert list(vp.PROFILES)[:9] == 'control queue wide pool group direct both cache plans'.split()
    changes = {
        'J': ['CP_Q8_DIRECT=1'], 'K': ['TALK_V_TIME=1'],
        'L': ['CP_WIDTHS=2', 'CP_PLAN=1'], 'P': ['VOCODER_THREADS=8']}
    changes['M'] = changes['J']+changes['K']
    changes['N'] = changes['M']+changes['L']
    changes['O'] = changes['N']+['REALME_VECTOR_PCM=1', 'REALME_REUSE_PROBE=1']
    for label, extra in changes.items():
        assert plan['settings'][label] == vp.settings('pool', 6, 16, extra)
    assert sweep.schedule('ABCDEFGHIJKLMNOP', 2, 20261229)[0] == 'AIFJBKNHCLMPDEGO'
    args.profiles, args.rounds, args.seed = 'HOQRS', 2, 20261229
    trial = sweep.prepare(args)
    assert trial['order'] == ['ARQBSOCHD', 'DHCOSBQRA']
    assert list(vp.PROFILES)[16:] == ['cache-pcm', 'cache-probe', 'cache-record']
    pcm, probe = 'REALME_VECTOR_PCM', 'REALME_REUSE_PROBE'
    for label, keys in [('Q', [pcm]), ('R', [probe]), ('S', [pcm, probe])]:
        assert trial['settings'][label] == dict(plan['settings']['H'], **dict.fromkeys(keys, '1'))
        assert vp.settings(sweep.LABELS[label], 6, 16, [k+'=0' for k in keys]) == plan['settings']['H']
    comparisons = sweep.compare([dict(round=1, label=k, wall_s=1, other_cores=0)
                                 for k in trial['order'][0]])
    assert {(r['label'],r['base']) for r in comparisons if r['label'] in 'QRS'} == (
        {(k,b) for k in 'QRS' for b in 'ADHO'} | {('S','Q'),('S','R')})
    rows = [dict(round=1, label='A', wall_s=10, other_cores=0),
            dict(round=2, label='D', wall_s=7, other_cores=1),
            dict(round=1, label='D', wall_s=8, other_cores=1)]
    paired = sweep.compare(rows)
    assert len(paired) == 2 and all(r['round'] == 1 and r['load_gap'] for r in paired)
    assert paired[1]['wall_ratio'] == 0.8
    outputs = [dict(index=i, samples=32, pcm_sha256='pcm', float_sha256='raw') for i in range(16)]
    test = dict(outputs=outputs, peak_live=16, warm=dict(outputs=outputs[:1]))
    assert len(sweep.signatures(test,16)['measured']) == 4
    for k in ('samples','float_sha256','pcm_sha256'):
        original = outputs[-1][k]
        outputs[-1][k] = 'different'
        try:
            sweep.signatures(test,16)
        except ValueError:
            pass
        else:
            raise AssertionError('missed '+k)
        outputs[-1][k] = original
    log = ('[backend] CPU threads: 6\nvocoder pool attached, capacity=12 poll=0\n'
           'SWEEP_MEASURE\nvocoder CPU workers=12\nvocoder panel=0 queue=1\n'
           '73 frame steps, 828 sentence frames\ngroups=0 direct_nodes=9 time_v_layers=2\n'
           'returns=0 evictions=2 plan_calls=32 (12 graphs, 24 built in all)\n'
           + ''.join('[realme] '+s+' 1.00 s 25.0%\n' for s in
                     ('vocoder','hand_back','predictor_compute','talker_compute'))+'SWEEP_END')
    assert sweep.observe(log, plan['settings']['O'], 1)['pool_attached']
    for line in ('capacity=12','queue=1','workers=12','direct_nodes=9','plan_calls=32','time_v_layers=2'):
        try:
            sweep.observe(log.replace(line,line.split('=')[0]+'=0'), plan['settings']['O'], 1)
        except ValueError:
            pass
        else:
            raise AssertionError('missed '+line)


def main():
    test_sweep()
    import contextlib, io
    sparse = ['voice_profiles.py', '--slide-mode', 'sparse', '--plan']
    with patch.dict(os.environ, REALME_SPARSE_CRF='12', REALME_SPARSE_KEYFRAME_S='6'):
        for extra, pair in [([], ('12', '6')), (['--sparse-crf', '16'], ('16', '6')),
                            (['--sparse-keyframe-s', '12'], ('12', '12')),
                            (['--sparse-crf', '18', '--sparse-keyframe-s', '24'], ('18', '24'))]:
            with patch('sys.argv', sparse+extra), contextlib.redirect_stdout(io.StringIO()) as output:
                assert vp.main() == 0
                result = json.loads(output.getvalue())
                assert result['profile'] == 'cache-record'
                video = result['video']
                assert video['REALME_EARLY_VIDEOS'] == 's0'
                assert (video['REALME_SPARSE_CRF'], video['REALME_SPARSE_KEYFRAME_S']) == pair
        for args in [sparse+['--sparse-crf','99'], sparse+['--sparse-keyframe-s','3'],
                     ['voice_profiles.py','--slide-mode','events','--sparse-crf','16','--plan']]:
            with patch('sys.argv', args), contextlib.redirect_stderr(io.StringIO()):
                try:
                    vp.main()
                except SystemExit as exc:
                    assert exc.code == 2
                else:
                    raise AssertionError(args)
    from realme.app.server import ENGINE_KEYS, rev_ignores
    from realme.app.jobs import JobRunner
    from realme.core.build import _excluded
    assert _excluded(Path('03_App/.env.old')) and _excluded(Path('03_App/math_cache.json'))
    assert not _excluded(Path('03_App/example.env'))
    base = vp.settings('control', 6, 16, [])
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        home, models = tree(root)
        rev.configure(home, threads=4, models=models)
        active = home/'local/active.json'
        saved = active.read_bytes()
        from types import SimpleNamespace
        from realme.pipeline import lecture
        from realme.adapters.tts_qwen3_dll import _engine_call
        with patch.dict(os.environ, clear=True), patch('os.cpu_count', return_value=12):
            tts = RealmeRevTTS(home=home)
            assert tts.threads == 4 and tts._quant() == 'q8_0'
            expected = {key: '1' for key in ('QWEN3_TTS_TALK_V_TIME', 'REALME_VECTOR_PCM',
                                             'REALME_REUSE_PROBE')}
            assert expected == {k:v for k,v in vp.settings('cache-record',6,16,[]).items()
                                if base[k] != v}
            @_engine_call
            def observe(engine):
                return {k: os.getenv(k) for k in expected}
            assert observe(tts) == expected
            assert all(k not in os.environ for k in expected)
            local = SimpleNamespace(base=tts, n=1, network=False)
            assert lecture.early_video_plan(local) is None and lecture.video_workers() == 4
            assert lecture.early_video_plan(SimpleNamespace(network=True)) == (4, None)
            with patch.dict(os.environ, vp.video_settings()):
                assert lecture.early_video_plan(local) == (2,4)
            with patch.dict(os.environ, vp.video_settings('deferred',2)):
                assert lecture.early_video_plan(local) is None and lecture.video_workers() == 2
                assert vp.video_settings() == {'REALME_EARLY_VIDEOS':'0','REALME_VIDEO_WORKERS':'2'}
            with patch.dict(os.environ, vp.video_settings('overlap')):
                assert lecture.early_video_plan(local) == (2,4)
            for mode, plan in [('s0', None), ('s2', (1,3)), ('s3', (1,2)), ('s4', (1,2))]:
                with patch.dict(os.environ, vp.video_settings(mode, 4)):
                    assert lecture.early_video_plan(local) == plan
                    assert lecture.early_video_plan(None) is None
                    assert lecture.early_video_plan(SimpleNamespace(network=True)) == (4, None)
                    assert lecture.video_workers() == 4
            for key in expected:
                with patch.dict(os.environ, {key:'0'}):
                    assert observe(tts) == dict(expected, **{key:'0'})
            with patch.dict(os.environ, base):
                assert observe(tts) == dict.fromkeys(expected,'0')
            with patch('realme.parbench.total_memory_gb',return_value=16):
                assert rev.batch_default() == 8
            with patch('realme.parbench.total_memory_gb',return_value=64):
                assert rev.batch_default() == 16
        for key, options in vp.OPTIONS.items():
            name = vp.full(key)
            assert name in ENGINE_KEYS and name not in rev_ignores()
            assert base[name] == options[0]
            custom = ['VOCODER_THREADS=8'] if key == 'VOCODER_POOL' else []
            for value in options:
                test = vp.settings('control', 6, 16, custom+[key+'='+value])
                assert test[name] == value
                assert vp.settings('control', 6, 16, custom+[name+'='+value, name+'='+options[0]])[name] == base[name]
        for label in vp.PROFILES:
            config = vp.settings(label, 6, 16, [])
            with patch.dict(os.environ, config):
                tts = RealmeRevTTS(home=home)
                assert tts.threads == 6 and tts.cp_steps == rev.DEFAULT_STEPS
                with rev.environment(tts._engine_environment()):
                    assert all(os.environ.get(k) == v for k, v in config.items())
                    assert os.environ['QWEN3_TTS_THREADS'] == '6'
        assert active.read_bytes() == saved
        for case in ('SECRET=1', 'CP_STEPS=8', 'V3_CB=65', 'VOCODER_THREADS=65',
                     'V3_SEVEN=fast', 'VOCODER_POOL=1', 'V3_SEVEN=ptr V3_BLOCKS=2',
                     'V3_QUEUE=1 V3_BLOCKS=0'):
            try:
                vp.settings('control', 6, 16, case.split())
            except ValueError:
                continue
            raise AssertionError(case)
        assert vp.settings('both', 6, 16, ['CP_Q8_DIRECT=0']) == vp.settings('group', 6, 16, [])
        jobs = root/'jobs.json'
        for items, count in [(None, 0), ([None, dict(id='a', kind='x', label='x', status='done')], 1)]:
            jobs.write_text(json.dumps(items))
            assert len(JobRunner(jobs).jobs) == count
        project = root/'install'
        (project/'00_Windows').mkdir(parents=True)
        app = project/'03_App'
        app.mkdir()
        (app/'same.py').write_bytes(b'a\r\n')
        (app/'new.py').write_bytes(b'b')
        (app/'code.py').write_bytes(b'edit')
        for k in ('.env', '.env.bak', 'voice.wav', 'jobs.json'):
            (app/k).write_bytes(b'private')
        refs = {'candidate': {'03_App/same.py':compare.digest(b'a\n'), '03_App/code.py':'old'}}
        out = root/'comparison.zip'
        report = compare.scan(project, refs, out)
        assert sorted(report['copied']) == ['03_App/code.py', '03_App/new.py']
        assert len(report['files']) == 3
        with zipfile.ZipFile(out) as z:
            assert z.read('review/03_App/code.py') == b'edit'
            assert not any(b'private' in z.read(k) for k in z.namelist())
    print('PASS: session controls, Studio adapter, job history and NUC comparison')


if __name__ == '__main__':
    main()
