from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import features
from features import frozen, np, h5py, ROOT, RAW, write, pinned


def build(arm, rank):
    frame = features.read_frame()
    reference = np.load(ROOT / 'reference.npy')
    start = time.monotonic()
    with h5py.File(RAW / 'waveforms.hdf5', 'r') as handle:
        for number in range(rank, 110, 2):
            folder = ROOT / 'cache' / f'{number:03d}'
            seal = json.loads((folder / 'AB.json').read_bytes())
            low, high = seal['start'], seal['end']
            filename = f'{arm}_C.npy'
            dest = folder / filename
            if dest.exists():
                pinned(dest, seal['files'][filename])
                continue
            values = np.empty((high-low,250,46),dtype='<f2')
            for begin in range(low, high, 32):
                end = min(high, begin+32)
                raw = features.waves_from(handle,frame.iloc[begin:end])[arm]
                block = features.conventional(raw,check=begin==low and number%10==0)
                if arm == 'A':
                    features.verify_rows(raw,block,reference,begin)
                values[begin-low:end-low] = block
            partial = folder / (filename+'.partial.npy')
            np.save(partial,values,allow_pickle=False)
            pinned(partial, seal['files'][filename])
            partial.replace(dest)
            print(arm, number, low, high, 'SHA256_MATCH', round(time.monotonic()-start,1),flush=True)


def main():
    assert (ROOT / 'raw.exit').read_text().strip() == '0'
    assert json.loads((ROOT / 'CRLBD_raw/exit.json').read_bytes())['actual_exit'] == 0
    assert frozen.sha256(features.__file__) == '73891a6e718dddc3bc696d00facd89da20dffbd0fe8b9b408ededdcbd59a76fe'
    frozen.configure('cpu',1)
    frame = features.read_frame()
    assert len(frame) == 112206
    manifest = json.loads((ROOT / 'input_manifest.json').read_bytes())
    with ProcessPoolExecutor(2) as pool:
        for arm in 'AB':
            jobs = [pool.submit(build,arm,rank) for rank in range(2)]
            for job in jobs:
                job.result()
            for group in range(5):
                name = arm+str(group)
                files = manifest[name]['files']
                assert len(files) == 22
                for relative, digest in files.items():
                    pinned(ROOT / relative,digest)
                write(ROOT / f'transfer/{name}/verified.json',dict(name=name,files=files,method='frozen raw reconstruction',source=frozen.sha256(__file__)))
            print('VERIFIED',arm,110,flush=True)


if __name__ == '__main__':
    main()
