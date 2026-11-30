"""Deploy a validated preference model, retaining the previous model outside the repo."""
from pathlib import Path
import argparse
from datetime import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tripmind.runtime import ensure_runtime
if __name__ == '__main__':
    ensure_runtime()
from evaluation.metrics import checkpoint_digest
from evaluation.evaluate import config_digest
from tripmind.config import resolve_project_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--evidence', required=True, help='Paired test comparison against the currently active model')
    parser.add_argument('--restart', action='store_true')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--port', type=int, default=7861)
    args = parser.parse_args(); os.chdir(ROOT)
    source = resolve_project_path(args.checkpoint); target = ROOT / 'models/preference'
    evidence = json.loads(resolve_project_path(args.evidence).read_text())
    if source == target: raise SystemExit('The selected model is already active')
    baseline = evidence.get('baseline', {})
    manifest = ROOT / 'data/processed/preference/manifest.json'
    valid = (evidence.get('passed') and evidence.get('split') == 'test'
        and evidence.get('model_sha256') == checkpoint_digest(source)
        and evidence.get('config_sha256') == config_digest(source)
        and evidence.get('dataset_sha256') == hashlib.sha256(manifest.read_bytes()).hexdigest()
        and baseline.get('model_sha256') == checkpoint_digest(target))
    if not valid: raise SystemExit('Evidence must match the candidate, current active model and frozen test data')
    subprocess.run([sys.executable, '-m','evaluation.check_model','--checkpoint',str(source)], check=True)
    backup = ROOT.parent.parent / 'TripMind-archive' / ('deployment-'+datetime.now().strftime('%Y%m%d-%H%M%S'))
    backup.mkdir(parents=True)
    stage = Path(tempfile.mkdtemp(prefix='.preference-', dir=ROOT / 'models'))
    shutil.copytree(source, stage, dirs_exist_ok=True)
    # Deployment needs inference weights only; optimizer/recovery state stays with the training run.
    for name in ['training_state.pt','progress.json']: (stage / name).unlink(missing_ok=True)
    metadata = json.loads((stage / 'preference_config.json').read_text())
    metadata['activation_evidence'] = str(resolve_project_path(args.evidence))
    (stage / 'preference_config.json').write_text(json.dumps(metadata, indent=2))
    subprocess.run([sys.executable,'-m','scripts.run','--stop'], check=True)
    target.rename(backup / 'preference')
    try: stage.rename(target)
    except BaseException:
        (backup / 'preference').rename(target); raise
    print('ACTIVATED', target, 'BACKUP', backup)
    if args.restart:
        subprocess.run([sys.executable,'-m','scripts.run','--background','--device',args.device,'--port',str(args.port)], check=True)

if __name__ == '__main__': main()
