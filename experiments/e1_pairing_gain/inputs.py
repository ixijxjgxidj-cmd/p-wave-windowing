import io
import subprocess
import tarfile
from e1 import OLD, SEEDS, TIER, WORK, read_json, track


def fetch():
    remote = 'projects/JEPA_ESIN_T3_20261217/phase_run/eval'
    files = {}
    for arm in 'AB':
        for seed in SEEDS:
            run = f'{arm}_{seed}'
            receipt = read_json(TIER / f'phase_run/hpc/receipts/eval/{run}/inference.json')
            for item in receipt['outputs']:
                if item['path'].endswith('_decoders.parquet'):
                    key = run + '/' + item['path'].split('/')[-1]
                    assert item['path'].endswith('/' + remote + '/' + key)
                    files[key] = (WORK / key.replace('/', '_'), item['sha256'])
    assert len(files) == 18
    missing = [name for name, (path, _) in files.items() if not path.exists()]
    if missing:
        source = subprocess.check_output(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', 'hpc',
                                          'tar -C ' + remote + ' -cf - ' + ' '.join(missing)], timeout=120)
        with tarfile.open(fileobj=io.BytesIO(source)) as archive:
            assert set(archive.getnames()) == set(missing)
            for name in missing:
                with files[name][0].open('xb') as stream:
                    stream.write(archive.extractfile(name).read())
    for path, expected in files.values():
        track(path, expected)
    ceed = WORK / 'CEED_EXP111_JOIN.parquet'
    if not ceed.exists():
        subprocess.run(['scp', '-q', '-o', 'BatchMode=yes', 'hpc:projects/JEPA_ESIN_PAIRED_20261212/primary/actual01/CA/JOIN.parquet',
                        str(ceed)], timeout=120, check=True)
    seal = read_json(OLD.parent / 'esin_recipe_b_phasenet_paired_20261212/primary/actual01/CA/PRIMARY_SEAL.json')
    track(ceed, seal['JOIN.parquet']['sha256'])
    print('Verified 18 PhaseNet decoder Parquets and 1 CEED join.')


if __name__ == '__main__':
    fetch()
