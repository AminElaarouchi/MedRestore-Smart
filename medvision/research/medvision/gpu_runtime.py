"""Device configuration only: importing or calling this module never starts training."""
import json
import os
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch

def configure_runtime():
    config = json.loads((Path(__file__).parent/'gpu_runtime.json').read_text())
    requested = os.environ.get('MEDVISION_DEVICE', config['device']).lower()
    if requested not in {'cuda','cpu','auto'}:
        raise ValueError('MEDVISION_DEVICE must be cuda, cpu or auto')
    if requested=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable. Select the MedVision GPU kernel and install requirements-cuda.txt; CPU is not silently substituted.')
    index = int(os.environ.get('MEDVISION_CUDA_INDEX',config['cuda_index']))
    device = torch.device(f'cuda:{index}' if requested!='cpu' and torch.cuda.is_available() else 'cpu')
    determinism = os.environ.get('MEDVISION_DETERMINISM', config['determinism'])
    if determinism not in {'strict','warn_only'}:
        raise ValueError('MEDVISION_DETERMINISM must be strict or warn_only')
    warn_only = device.type=='cuda' and determinism=='warn_only'
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True,warn_only=warn_only)
    details = {'requested_device':requested,'device':str(device),'torch':str(torch.__version__),
               'cuda_runtime':torch.version.cuda,'determinism':'warn_only_cuda' if warn_only else 'strict',
               'batch_size':int(os.environ.get('MEDVISION_BATCH_SIZE',config['batch_size'])),
               'cublas_workspace_config':os.environ['CUBLAS_WORKSPACE_CONFIG'],
               'cudnn_benchmark':False,'tf32':False}
    if details['batch_size']<1: raise ValueError('Batch size must be positive')
    if device.type=='cuda':
        torch.cuda.set_device(device)
        properties = torch.cuda.get_device_properties(device)
        details.update(gpu_name=properties.name,vram_gib=properties.total_memory/1024**3,
                       compute_capability=list(torch.cuda.get_device_capability(device)))
    return device,details
