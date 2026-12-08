"""Pack the metadata-only inputs into one ZIP archive per folder for the Zenodo deposit.

Zenodo accepts at most 100 files per record, so each input folder becomes one uncompressed ZIP archive whose
members keep their folder name (brain/..., survey/...). Unzipping every archive in one directory restores the
layout that scripts/run_analysis.py reads. Members are sorted and carry a fixed timestamp, so the archives are
reproducible. Every member listed in input_manifest.json is checked against its SHA-256 checksum, and the size and
checksum of each archive are added to the manifest, which is written to both directories with the README.

Example
  python scripts/package_inputs.py --inputs Zenodo_inputs --output Zenodo_upload
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import zipfile

FOLDERS = ['brain', 'brain_ABCA2', 'survey', 'spatch', 'tma_cells']
STAMP = (2026, 12, 1, 0, 0, 0)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b''):
            digest.update(chunk)
    return digest.hexdigest()


def pack(inputs, folder, archive, listed):
    """Write one folder to an uncompressed archive and check its members against the manifest."""
    members = sorted(p for p in (inputs/folder).rglob('*') if p.is_file() and p.name != '.DS_Store')
    tmp = archive.with_name('.tmp-'+archive.name)
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_STORED) as z:
        for path in members:
            info = zipfile.ZipInfo(path.relative_to(inputs).as_posix(), STAMP)
            info.create_system, info.external_attr = 3, 0o644 << 16
            z.writestr(info, path.read_bytes())
    with zipfile.ZipFile(tmp) as z:
        names = z.namelist()
        for name in names:
            if name in listed:
                assert hashlib.sha256(z.read(name)).hexdigest() == listed[name]['sha256'], name
    missing = [f for f in listed if f.startswith(folder+'/') and f not in names]
    assert not missing, missing
    tmp.replace(archive)
    return len(names)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--inputs', type=Path, required=True, help='Unpacked inputs with input_manifest.json.')
    parser.add_argument('--output', type=Path, required=True, help='Directory for the files to upload.')
    args = parser.parse_args()
    inputs, output = args.inputs.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((inputs/'input_manifest.json').read_text())
    listed = {f['file']: f for f in manifest['files']}
    archives = []
    for folder in FOLDERS:
        archive = output/f'{folder}.zip'
        count = pack(inputs, folder, archive, listed)
        archives.append(dict(file=archive.name, folder=folder+'/', files=count, bytes=archive.stat().st_size,
                             sha256=sha256(archive)))
        print(archive.name, count, 'files', archive.stat().st_size, 'bytes', flush=True)
    manifest['archives'] = archives
    text = json.dumps(manifest, indent=1)+'\n'
    for directory in (inputs, output):
        tmp = directory/'.tmp-input_manifest.json'
        tmp.write_text(text)
        tmp.replace(directory/'input_manifest.json')
    shutil.copyfile(inputs/'README.md', output/'README.md')


if __name__ == '__main__':
    main()
