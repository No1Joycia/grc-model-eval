"""Verify the final merged GGUF against the reviewed manifest without loading it."""
import argparse
import hashlib
import json
from pathlib import Path


def verify(path, manifest):
    path = Path(path)
    entries = [item for item in manifest['exports'] if item['file'] == path.name]
    if len(entries) != 1:
        raise ValueError('Use the exact export filename listed in the final model manifest.')
    expected = entries[0]
    if path.stat().st_size != expected['bytes']:
        raise ValueError('Model size mismatch; obtain the complete final export.')
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != expected['sha256']:
        raise ValueError('Model SHA-256 mismatch; do not evaluate this file as the final candidate.')
    return digest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('model', type=Path)
    args = cli.parse_args()
    manifest = json.loads((Path(__file__).resolve().parents[1] / 'models/final-nanbeige/manifest.json').read_text())
    try:
        digest = verify(args.model, manifest)
    except (OSError, ValueError) as error:
        cli.exit(2, str(error) + '\n')
    print(manifest['candidate_id'] + ': verified ' + args.model.name + ' SHA-256 ' + digest)


if __name__ == '__main__':
    main()
