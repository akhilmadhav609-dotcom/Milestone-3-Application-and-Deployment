import argparse
import hashlib
import json
from pathlib import Path
import zipfile

# Verify and extract the Colab archive.
parser=argparse.ArgumentParser()
parser.add_argument('archive',type=Path)
args=parser.parse_args()
root=Path(__file__).resolve().parent/'artifacts'
root.mkdir(exist_ok=True)
with zipfile.ZipFile(args.archive) as z:
    manifest=json.loads(z.read('manifest.json'))
    required={'model_weights.pt','training_normalisation.npz','config.json','labels.json','notebook_parity.csv'}
    if not required.issubset(manifest):
        raise ValueError('Incomplete model archive.')
    for name,digest in manifest.items():
        dest=(root/name).resolve()
        if not dest.is_relative_to(root.resolve()) or hashlib.sha256(z.read(name)).hexdigest()!=digest:
            raise ValueError(f'Invalid artifact: {name}')
    for name in manifest:
        dest=root/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(z.read(name))
    (root/'manifest.json').write_bytes(z.read('manifest.json'))
print('Verified and extracted',len(manifest),'files.')
