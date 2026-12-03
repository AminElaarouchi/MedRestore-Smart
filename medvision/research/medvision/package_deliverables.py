"""Bundle the verified notebook study without datasets or credentials."""
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
models = json.loads((ROOT / 'outputs/model_manifests.json').read_text())
files = [*ROOT.glob('*.py'), ROOT / 'README.md', ROOT / 'requirements.txt',
         ROOT / 'MedVision_Segmentation_Executed.ipynb',
         ROOT / 'report/MedVision_Comparative_Report.pdf',
         *[p for p in (ROOT / 'outputs').iterdir() if p.is_file()],
         *[ROOT / 'checkpoints' / m['checkpoint'] for m in models]]
destination = ROOT / 'MedVision_Deliverables.zip'
with zipfile.ZipFile(destination, 'w', zipfile.ZIP_DEFLATED) as bundle:
    for file in files:
        bundle.write(file, str(Path('medvision') / file.relative_to(ROOT)))
with zipfile.ZipFile(destination, 'r') as bundle:
    assert bundle.testzip() is None
print(f'Packaged {len(files)} files, {destination.stat().st_size} bytes. Dataset, runtime logs and credentials excluded.')
