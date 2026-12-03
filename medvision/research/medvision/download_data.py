"""Download only the assignment-listed Kvasir-SEG from its publisher."""
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
URL = 'https://datasets.simula.no/downloads/kvasir-seg.zip'

def prepare():
    DATA.mkdir(exist_ok=True)
    archive = DATA / 'kvasir-seg.zip'
    if not archive.exists():
        partial = archive.with_suffix('.part')
        offset=partial.stat().st_size if partial.exists() else 0
        request=urllib.request.Request(URL,headers={'Range':f'bytes={offset}-'} if offset else {})
        with urllib.request.urlopen(request, timeout=240) as response, partial.open('ab' if response.status==206 else 'wb') as dest:
            while block := response.read(256 * 1024):
                dest.write(block)
        partial.replace(archive)
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            target = (DATA / member.filename).resolve()
            if not target.is_relative_to(DATA.resolve()):
                raise ValueError('Unsafe archive path')
        z.extractall(DATA)
    manifest = {'url': URL, 'sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
                'bytes': archive.stat().st_size, 'terms': 'Research/education only; cite Jha et al., Kvasir-SEG, MMM 2020.'}
    (ROOT / 'outputs').mkdir(exist_ok=True)
    (ROOT / 'outputs/dataset_source.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    return DATA / 'Kvasir-SEG'

if __name__ == '__main__':
    prepare()
