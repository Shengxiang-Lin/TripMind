"""Reproduce the frozen user-disjoint preference sample from raw GenUP files."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tripmind.runtime import ensure_runtime
if __name__ == '__main__':
    ensure_runtime()
from tqdm import tqdm
from tripmind.config import get_config, resolve_project_path
from tripmind.processing.genup import iter_preference_contexts

SOURCES = {'nyc': 'FourSquare-NYC-POI', 'tky': 'FourSquare-TKY-POI', 'ca': 'Gowalla-CA-POI'}


def compact_profile(value):
    value = re.sub(r'^\s*You are user\s+\d+\s*(?:and\s+)?', '', value, flags=re.I)
    pieces = []
    for pattern in [r'(Age:.*?)(?=You have|User \d+|$)', r'preferences:\s*(.*?)(?=You have|User \d+|$)', r'routines:\s*(.*?)(?=User \d+|$)']:
        match = re.search(pattern, value, flags=re.S | re.I)
        if match: pieces.append(' '.join(match.group(1).split()))
    return ('; '.join(pieces) or ' '.join(value.split()))[:900]


def verify_dataset(root):
    manifest = json.loads((root / 'manifest.json').read_text())
    users = {s: set() for s in ('train', 'validation', 'test')}
    counts = {s: 0 for s in users}
    for filename, expected in manifest['artifacts'].items():
        file = root / filename
        if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError('Dataset digest mismatch: ' + filename)
        for line in file.read_text().splitlines():
            row = json.loads(line); split = row['split']
            users[split].add(row['user_key']); counts[split] += 1
            categories = [x['category'] for x in [row['positive_candidate'], *row['negative_candidates']]]
            if len(categories) != int(manifest.get('split_negatives_per_positive',{}).get(split,manifest.get('negatives_per_positive',4)))+1:
                raise ValueError('Candidate count differs from manifest')
            positive_id = row['positive_candidate']['category_id']
            if any(c['category_id'] == positive_id for c in row['negative_candidates']):
                raise ValueError('Frozen negatives must use different upstream category IDs')
    if any(users[a] & users[b] for a, b in [('train','validation'), ('train','test'), ('validation','test')]):
        raise ValueError('User leakage across splits')
    return dict(contexts=counts, users={s: len(u) for s, u in users.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='data/processed/preference')
    args = parser.parse_args(); output = resolve_project_path(args.output)
    if (output / 'manifest.json').is_file():
        print('VERIFIED EXISTING DATA', json.dumps(verify_dataset(output))); return
    if output.exists() and any(output.iterdir()): raise SystemExit('Refusing to overwrite incomplete/nonempty output')
    protocol = json.loads((ROOT / 'configs/preference_split.json').read_text())
    raw = resolve_project_path(get_config()['data']['raw_dir'])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.preference-', dir=output.parent) as temporary:
        stage = Path(temporary)
        for source, dataset in SOURCES.items():
            ids = protocol['records'][source]
            wanted = {cid for values in ids.values() for cid in values}; found = {}
            rows = iter_preference_contexts(raw / f'genup-{source}', dataset_name=dataset,
                source_url=f'https://huggingface.co/datasets/w11wo/{dataset}',
                negatives_per_positive=4, hard_negative_fraction=0.0, validation_fraction=.1, split_by_user=True)
            for row in tqdm(rows, desc=f'Prepare {source}', unit='context'):
                if row['context_id'] in wanted:
                    found[row['context_id']] = row
            if set(found) != wanted: raise ValueError(f'Raw data differs from frozen split: {source}')
            for split, context_ids in ids.items():
                file = stage / f'{source}-{split}.jsonl'
                with file.open('w', encoding='utf-8') as stream:
                    for cid in context_ids:
                        row = found[cid]
                        row = dict(row, original_user_split=row['split'], split=split,
                            profile_text=compact_profile(row.get('profile_text', '')),
                            preparation='v3_parameter_unseen_user_holdout')
                        stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
                expected = protocol['artifacts'][file.name]
                if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
                    raise ValueError('Reproduced data differs: ' + file.name)
        manifest = json.loads((ROOT / 'reports/reference/dataset.json').read_text())
        manifest.pop('baseline_checkpoint', None); manifest.pop('baseline_sha256', None)
        manifest.update(provenance='reports/reference/dataset.json', split_protocol='configs/preference_split.json')
        (stage / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
        print('PREPARED', json.dumps(verify_dataset(stage)))
        output.mkdir(exist_ok=True)
        for file in stage.iterdir(): file.rename(output / file.name)
    print('DATA READY', output)

if __name__ == '__main__': main()
