"""Download the pretrained base; trained LoRA weights are maintained separately."""
from pathlib import Path
import argparse
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tripmind.runtime import ensure_runtime
if __name__ == '__main__':
    ensure_runtime()
from huggingface_hub import snapshot_download

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--revision', default='main')
    args = parser.parse_args()
    path = ROOT / 'models/base/qwen2.5-0.5b-instruct'
    if (path / 'config.json').is_file() and any(path.glob('*.safetensors')):
        print('Base model already present:', path); return
    snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', revision=args.revision, local_dir=path)
    print('Base model ready:', path)
if __name__ == '__main__': main()
