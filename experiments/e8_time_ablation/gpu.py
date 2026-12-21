import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def unpack(name):
    import tarfile
    import zstandard
    spec = json.loads(Path('input_manifest.json').read_bytes())[name]
    folder = Path('transfer') / name
    source = folder / 'data.tar.zst'
    if not source.exists():
        with source.with_suffix('.partial').open('wb') as stream:
            for part in sorted(folder.glob('*.part')):
                stream.write(part.read_bytes())
        source.with_suffix('.partial').replace(source)
    assert source.stat().st_size == spec['bytes'] and sha(source) == spec['sha256'], name
    seen = set()
    with source.open('rb') as raw, zstandard.ZstdDecompressor().stream_reader(raw) as decoded, tarfile.open(fileobj=decoded, mode='r|') as tar:
        for item in tar:
            assert item.isfile() and item.name in spec['files'] and item.name not in seen
            tar.extract(item, path=ROOT, filter='data')
            assert sha(Path(item.name)) == spec['files'][item.name]
            seen.add(item.name)
    assert seen == set(spec['files'])
    (folder / 'verified.json').write_text(json.dumps(dict(name=name, files=len(seen), sha256=spec['sha256'])))
    print(name, 'verified', len(seen), flush=True)


def initialize():
    import train
    assert sha(Path('train.py')) == '1a370c9e9bbc1157612090fd7b160394629c6bd5208b43bb129a634683baf7e5'
    assert sha(Path('features.py')) == '73891a6e718dddc3bc696d00facd89da20dffbd0fe8b9b408ededdcbd59a76fe'
    train.SIZES = {'C': 46, 'C_no_time': 41}
    train.OUT.mkdir(exist_ok=True)
    train.frozen.configure('cuda', 1)
    torch = train.torch
    gpu = torch.cuda.get_device_properties(0)
    assert 'T4' in gpu.name and torch.cuda.device_count() == 1
    info = dict(**train.frozen.runtime(), gpu=gpu.name, vram_bytes=gpu.total_memory,
                capability=list(torch.cuda.get_device_capability()), cudnn=torch.backends.cudnn.version(),
                driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'], text=True).strip(),
                gpu_uuid=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'], text=True).strip(),
                cudnn_benchmark=torch.backends.cudnn.benchmark, cudnn_deterministic=torch.backends.cudnn.deterministic,
                matmul_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
                pandas=train.pd.__version__, CUBLAS_WORKSPACE_CONFIG=os.environ['CUBLAS_WORKSPACE_CONFIG'],
                train_sha256=sha(Path('train.py')), wrapper_sha256=sha(Path(__file__)), scaler_sha256=sha(Path('scaler.npz')),
                seeds=list(train.SEEDS), widths=train.SIZES, params={name:sum(param.numel() for param in train.Readout(width).parameters()) for name,width in train.SIZES.items()})
    target = Path('runtime.json')
    if target.exists():
        assert json.loads(target.read_bytes()) == info
    else:
        train.write(target, info)
    print(json.dumps(info), flush=True)
    frame = train.read_frame()
    frame['p_sample'] = frame.A_p_sample
    return train, frame


def run():
    train, frame = initialize()
    for seed in train.SEEDS:
        train.frozen.seed_state(seed)
        actual = train.Readout(46)
        train.frozen.seed_state(seed)
        train.compare_state(actual.state_dict(), train.frozen.TemporalReadout(46).state_dict())
    train.qualify(frame)
    for arm in 'AB':
        for number in range(5):
            marker = ROOT / f'transfer/{arm}{number}/verified.json'
            deadline = time.monotonic() + 3600
            while not marker.exists():
                assert time.monotonic() < deadline, marker
                time.sleep(5)
        train.train(frame, ['C_no_time','C'], [arm])
    print('ALL_12_SELECTED', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'unpack':
        for group in sys.argv[2:]:
            unpack(group)
    elif sys.argv[1] == 'train':
        run()
    elif sys.argv[1] == 'inspect':
        initialize()
