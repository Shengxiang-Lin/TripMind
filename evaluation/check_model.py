"""Verify saved LoRA/full scoring checkpoints load and score deterministically."""
from pathlib import Path
import argparse,sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tripmind.runtime import ensure_runtime
if __name__ == '__main__':
    ensure_runtime()

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--checkpoint',type=Path,required=True);args=parser.parse_args()
    import torch
    from tripmind.preference_model import PreferenceScorer
    torch.set_num_threads(4)
    scorer=PreferenceScorer(args.checkpoint,device='cpu',batch_size=2)
    prompts=['Traveler likes museums. History: Museum -> Art Museum. Category: Museum.',
             'Traveler likes museums. History: Museum -> Art Museum. Category: Park.']
    a=scorer.score_prompts(prompts);b=scorer.score_prompts(prompts)
    assert all(torch.isfinite(torch.tensor(a)))
    torch.testing.assert_close(torch.tensor(a),torch.tensor(b),rtol=1e-5,atol=1e-5)
    has_adapter=(args.checkpoint/'backbone/adapter_config.json').is_file()
    if has_adapter:assert scorer.model.backbone.peft_config['default'].r==scorer.metadata['lora_rank']
    print('CHECKPOINT LOAD PASSED',json.dumps(dict(adapter=has_adapter,scores=a)))
if __name__=='__main__':main()
