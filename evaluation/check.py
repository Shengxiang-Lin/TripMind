"""Validate the active data/model and exercise the entire application."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tripmind.runtime import ensure_runtime
if __name__ == '__main__':
    ensure_runtime()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--live', action='store_true', help='Also call configured Qwen and ORS APIs')
    parser.add_argument('--resume-test', action='store_true', help='Also compare full vs resumed tiny GPU training')
    args = parser.parse_args(); os.chdir(ROOT)
    output = ROOT / 'reports/checks'; output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false',
                   TRIPMIND_PREFERENCE_DEVICE=args.device, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    if not args.live:
        env.update(TRIPMIND_ROUTE_PROVIDER='local', TRIPMIND_REALTIME_PROVIDER='local')
    commands = [
        ('unit', ['-m','unittest','discover','-s','tests','-v']),
        ('data', ['-m','training.prepare_data']),
        ('model', ['-m','evaluation.check_model','--checkpoint','models/preference']),
        ('history', ['-m','evaluation.check_history']),
        ('trip', ['-m','evaluation.check_trip','--learned']),
        ('ui', ['-m','evaluation.check_ui','--learned']),
    ]
    if args.live:
        commands.append(('live', ['-m','evaluation.check_ui','--learned','--live']))
    if args.resume_test: commands.append(('resume', ['-m','evaluation.check_resume','--device',args.device]))
    results = {}
    for name, command in commands:
        print('CHECK', name, flush=True)
        with (output / (name+'.log')).open('w') as log:
            result = subprocess.run([sys.executable,*command], env=env, stdout=log, stderr=subprocess.STDOUT)
        results[name] = result.returncode == 0
        if result.returncode:
            print((output / (name+'.log')).read_text()[-6000:]); break
    report = dict(time=datetime.now().isoformat(), passed=all(results.values()), checks=results)
    (output / 'summary.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not report['passed']: raise SystemExit(1)

if __name__ == '__main__': main()
