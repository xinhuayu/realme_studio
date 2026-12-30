"""Read a local Studio tree without importing it. Write a private review ZIP beside the kit."""
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import time
import zipfile


def digest(data):
    if b'\x00' not in data:
        data = data.replace(b'\r\n', b'\n')
    return hashlib.sha256(data).hexdigest()


def linked(p):
    info = p.lstat()
    return stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 1024


def safe(p):
    return p.name == 'example.env' or ('.env' not in p.name.lower() and
        p.suffix.lower() not in {'.pem', '.key', '.pfx', '.wav', '.mp3', '.mp4', '.gguf', '.zip', '.pyc'}
        and p.name.lower() not in {'math_cache.json', 'jobs.json', 'active.json', 'credentials.json'})


def scan(root, refs, output):
    if not root.is_dir() or linked(root) or any(x.lower() == 'onedrive' for x in root.resolve().parts):
        raise ValueError('Expected a local RealMe installation')
    if output.resolve().is_relative_to(root.resolve()):
        raise ValueError('Keep this kit outside RealMe')
    known = set().union(*(set(d) for d in refs.values()))
    files, copies, skipped = {}, [], []
    code = {'.py', '.cpp', '.c', '.h', '.hpp', '.inc', '.cmake', '.bat', '.cmd',
            '.ps1', '.js', '.html', '.css', '.toml', '.cu', '.cuh', '.sh'}
    skip = {'tools', '_private', '_archive', '.git', '__pycache__', '.venv',
            'venv', 'projects', 'renders', '_work', 'node_modules', '.pytest_cache'}
    def walk(folder):
        for p in folder.iterdir():
            if p.name.lower() in skip or not safe(p):
                continue
            if linked(p):
                skipped.append(p.relative_to(root).as_posix())
            elif p.is_dir():
                yield from walk(p)
            elif p.is_file():
                yield p
    def paths():
        for folder in ('00_Windows', '03_App'):
            d = root/folder
            if linked(d):
                raise ValueError('Unexpected link at '+folder)
            yield from walk(d)
        for p in root.iterdir():
            if not linked(p) and p.name in known and safe(p) and p.is_file():
                yield p
        # A rebuild replaces this exported copy. Check for independent native edits.
        d = root
        for name in ('tools', 'realme-rev-qwen3-tts', 'source'):
            d = d/name
            if not d.exists():
                return
            if linked(d):
                skipped.append(d.relative_to(root).as_posix())
                return
        yield from walk(d)
    with zipfile.ZipFile(output, 'x', zipfile.ZIP_DEFLATED) as z:
        for p in paths():
            k = p.relative_to(root).as_posix()
            if k not in known and p.suffix.lower() not in code and p.name != 'CMakeLists.txt':
                continue
            if p.stat().st_size > 32*1024*1024:
                skipped.append(k)
                continue
            data = p.read_bytes()
            files[k] = h = digest(data)
            if all(h != d.get(k) for d in refs.values()):
                if p.suffix.lower() in code or p.name == 'CMakeLists.txt' or (
                        k in known and p.suffix.lower() in {'.md', '.txt', '.cff'}):
                    z.writestr('review/'+k, data)
                    copies.append(k)
        changes = sorted(k for k in files if all(files[k] != d.get(k) for d in refs.values()))
        result = dict(files=files, unique=changes, copied=copies, skipped=skipped,
                      missing=sorted(set(refs['candidate'])-set(files)))
        z.writestr('comparison.json', json.dumps(result, indent=1))
    return result


if __name__ == '__main__':
    here = Path(__file__).resolve().parent
    root = Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Documents/RealMe'
    refs = json.loads((here/'references.json').read_text(encoding='utf-8'))
    output = here/time.strftime('NUC_review_%Y%m%d_%H%M%S.zip')
    report = scan(root, refs, output)
    print('Read-only comparison finished.', len(report['files']), 'files checked.')
    print(len(report['unique']), 'unmatched,', len(report['skipped']), 'skipped. Review before update.')
    print('Private result:', output.name)
