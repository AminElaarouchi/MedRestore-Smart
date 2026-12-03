"""Finish the GPU setup after freeing disk space. Never starts model training."""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent
VENV=(ROOT.parents[1]/'.venv-seg').resolve()
WHEEL=Path(tempfile.gettempdir())/'medvision-cuda-wheel/torch-2.6.0+cu124-cp312-cp312-win_amd64.whl'
SHA256='3313061c1fec4c7310cf47944e84513dcd27b6173b72a349bb7ca68d0ee6e9c0'

def main():
    assert Path(sys.executable).resolve().is_relative_to(VENV), 'Use the project .venv-seg interpreter'
    free=shutil.disk_usage(VENV).free/1024**3
    if free<6:
        raise RuntimeError(f'Need at least6GiB free before installation; currently {free:.2f}GiB. No changes made.')
    assert WHEEL.exists(), 'Run setup_cuda_download.py to download the official package'
    with WHEEL.open('rb') as stream:
        assert hashlib.file_digest(stream,'sha256').hexdigest()==SHA256
    subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check',
                    '--no-cache-dir','--no-deps',str(WHEEL)],check=True)
    subprocess.run([sys.executable,str(ROOT/'verify_gpu.py')],check=True)
    subprocess.run([sys.executable,'-m','ipykernel','install','--user','--name','medvision-gpu',
                    '--display-name','Python (MedVision GPU - RTX 2060)'],check=True)
    report=json.loads((ROOT/'gpu_setup/verification.json').read_text())
    assert report['status']=='PASS' and report['optimizer_steps']==0
    status={'status':'PASS','gpu_runtime_verified':True,'kernel_registered':True,
            'training_epochs_started':0,'verification':'verification.json'}
    (ROOT/'gpu_setup/status.json').write_text(json.dumps(status,indent=2))
    import nbformat
    notebook_path=ROOT/'MedVision_GPU_Ready.ipynb'
    notebook=nbformat.read(notebook_path,as_version=4)
    prefix='> STATUS: CUDA installation is pending free disk space. The CPU environment was restored. See GPU_SETUP.md. No GPU training cells have been executed.\n\n'
    if notebook.cells[0].source.startswith(prefix): notebook.cells[0].source=notebook.cells[0].source[len(prefix):]
    notebook.metadata['gpu_setup_status']='verified'
    nbformat.write(notebook,notebook_path)
    print('GPU configured and smoke-tested; no training epochs started.')

if __name__=='__main__':
    main()
