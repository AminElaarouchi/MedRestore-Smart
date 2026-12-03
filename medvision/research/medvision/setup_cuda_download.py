"""Download the pinned official Windows CUDA wheel with resumable ranges and SHA256 verification."""
import concurrent.futures
import hashlib
import html
import json
import re
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

INDEX = 'https://download.pytorch.org/whl/cu124/torch/'
NAME = 'torch-2.6.0+cu124-cp312-cp312-win_amd64.whl'

def main():
    page = urllib.request.urlopen(INDEX, timeout=60).read().decode()
    links = [html.unescape(x) for x in re.findall(r'href="([^"]+)"', page)]
    source = next(x for x in links if urllib.parse.unquote(x.split('#')[0]).endswith('/'+NAME))
    source = urllib.parse.urljoin(INDEX, source)
    url, fragment = source.split('#', 1)
    expected_hash = urllib.parse.parse_qs(fragment)['sha256'][0]
    head = urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=60)
    size = int(head.headers['Content-Length'])
    directory = Path(tempfile.gettempdir()) / 'medvision-cuda-wheel'
    directory.mkdir(exist_ok=True)
    target = directory / NAME
    state_file = directory / 'download-state.json'
    chunk_size = 1024 * 1024
    count = (size + chunk_size - 1) // chunk_size
    metadata = {'url':url, 'sha256':expected_hash, 'bytes':size, 'chunk_size':chunk_size}
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    previous=state.get('metadata',{})
    if (previous.get('url')==url and previous.get('sha256')==expected_hash and previous.get('bytes')==size
            and previous.get('chunk_size',0)>chunk_size and target.exists() and target.stat().st_size==size):
        old_size=previous['chunk_size']
        expanded=[]
        for index in state['done']:
            expanded.extend(range(index*old_size//chunk_size,min(count,(min(size,(index+1)*old_size)+chunk_size-1)//chunk_size)))
        state={'metadata':metadata,'done':sorted(set(expanded))}
        state_file.write_text(json.dumps(state))
    if state.get('metadata') != metadata or not target.exists() or target.stat().st_size != size:
        state = {'metadata':metadata, 'done':[]}
        with target.open('wb') as stream:
            stream.truncate(size)
    done = set(state['done'])
    print(json.dumps({'wheel':NAME,'size_gib':round(size/1024**3,2),'resumed_chunks':len(done),'chunks':count}),flush=True)
    def download(index):
        start = index * chunk_size
        end = min(size-1, start+chunk_size-1)
        for attempt in range(8):
            try:
                transfer_url=url.replace('download-r2.pytorch.org','download.pytorch.org')+f'?medvision_range={start}-{end}'
                header_file=directory/f'chunk-{index}.headers'
                result=subprocess.run(['curl.exe','--fail','--location','--silent','--show-error',
                    '--connect-timeout','15','--max-time','60','--range',f'{start}-{end}',
                    '--max-filesize',str(end-start+1),'--dump-header',str(header_file),transfer_url],
                    capture_output=True,check=True)
                headers=header_file.read_text().lower(); header_file.unlink()
                assert f'content-range: bytes {start}-{end}/{size}' in headers
                data=result.stdout
                assert len(data) == end-start+1
                with target.open('r+b') as stream:
                    stream.seek(start); stream.write(data)
                return index
            except Exception as exc:
                if attempt==0: print(f'Retrying chunk {index}: {type(exc).__name__}: {getattr(exc,"stderr",str(exc))!s:.160}',flush=True)
                if attempt == 7: raise
                time.sleep(2*(attempt+1))
    last_report = time.monotonic()
    pool=concurrent.futures.ThreadPoolExecutor(max_workers=16)
    try:
        pending = [pool.submit(download,i) for i in range(count) if i not in done]
        for future in concurrent.futures.as_completed(pending):
            done.add(future.result())
            state['done'] = sorted(done)
            state_file.write_text(json.dumps(state))
            if time.monotonic()-last_report >= 15 or len(done)==count:
                print(f'Downloaded {len(done)}/{count} chunks ({100*len(done)/count:.1f}%)',flush=True)
                last_report=time.monotonic()
    except Exception:
        pool.shutdown(wait=False,cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)
    sha = hashlib.file_digest(target.open('rb'),'sha256').hexdigest()
    assert sha == expected_hash, 'Official wheel SHA256 mismatch; do not install'
    print(json.dumps({'verified_path':str(target),'sha256':sha,'verified':True}),flush=True)

if __name__ == '__main__':
    main()
