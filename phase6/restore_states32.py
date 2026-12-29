"""Recover only the requested Phase 6 step-32 checkpoints, without starting training."""
import argparse
import csv
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
REV = '43e6e70eedc9ce9e546bfb8fe19ac21bc78c0acd'
BASE = f'https://raw.githubusercontent.com/soft-ice-cream/optimizer-dynamics/{REV}/phase6/states32/'


def manifest():
    with (HERE/'results/clean16_check/manifest.csv').open(encoding='utf-8-sig') as f:
        return {Path(r['file']).stem + '.pt': r['checkpoint_sha256']
                for r in csv.DictReader(f) if r['checkpoint_sha256']}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', nargs='*', help='Exact names from the list')
    parser.add_argument('--all', action='store_true', help='Restore all eight files')
    args = parser.parse_args()
    records = manifest()
    if not args.all and not args.files:
        print('\n'.join(records))
        return
    if not set(args.files).issubset(records):
        parser.error('Specify only names from the manifest')
    folder = HERE/'states32'
    folder.mkdir(exist_ok=True)
    for name in (records if args.all else args.files):
        dest = folder/name
        if dest.exists():
            if digest(dest) != records[name]:
                raise ValueError(f'Refusing to overwrite mismatched {dest}')
            print('Already verified', name)
            continue
        with NamedTemporaryFile(dir=folder, delete=False) as f:
            tmp = Path(f.name)
        try:
            with urlopen(BASE+name, timeout=120) as source, tmp.open('wb') as f:
                for data in iter(lambda: source.read(1024 * 1024), b''):
                    f.write(data)
            if digest(tmp) != records[name]:
                raise ValueError(f'Bad SHA-256 for {name}')
            if dest.exists():
                raise FileExistsError(dest)
            tmp.rename(dest)
            print('Verified',name)
        finally:
            tmp.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
