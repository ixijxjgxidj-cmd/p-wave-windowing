"""Verify a release tree with the Python standard library."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile

from windowing import ROOT, require


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def verify_tree(folder):
    folder = folder.resolve(strict=True)
    entries = {}
    for line in (folder / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        checksum, sep, name = line.partition('  ')
        require(sep and re.fullmatch('[0-9a-f]{64}', checksum), 'Invalid checksum entry')
        member = (folder / name).resolve(strict=True)
        require(member.is_relative_to(folder) and member.is_file() and member not in entries,
                f'Invalid or duplicate member {name}')
        require(digest(member) == checksum, f'Checksum mismatch for {name}')
        entries[member] = checksum
    require(entries, 'Empty checksum manifest')
    return len(entries)


class WindowData:
    def __init__(self, source):
        self.source = Path(source).resolve(strict=True)
        self.expected = json.loads((ROOT / 'metadata/data_sha256.json').read_text(encoding='utf-8'))
        require(len(self.expected) == 13, 'Expected 13 data tables')
        self.tables = {}

    def get(self, name):
        if name not in self.tables:
            import io
            import pandas as pd

            member = f'detail/{name}.parquet'
            checksum = self.expected[member]
            if self.source.is_dir():
                content = (self.source / member).read_bytes()
            else:
                with zipfile.ZipFile(self.source) as archive:
                    content = archive.read('esin-window-data/' + member)
            require(hashlib.sha256(content).hexdigest() == checksum, f'Data mismatch for {member}')
            self.tables[name] = pd.read_parquet(io.BytesIO(content))
        return self.tables[name]

    def load_all(self):
        return {Path(member).stem: self.get(Path(member).stem) for member in self.expected}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, nargs='?', default=ROOT)
    print(f'Verified {verify_tree(parser.parse_args().folder)} file hashes.')
