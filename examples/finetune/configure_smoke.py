"""Apply a tiny engineering recipe before preparation; never edit an existing run."""
from pathlib import Path
import sys
import yaml

root=Path(sys.argv[1]).resolve()
if any((root/name).exists() for name in ('prepared','run.json','execution.json')):
    raise SystemExit('Use a new project: configuration must be reviewed before preparation.')
path=root/'config.yaml';config=yaml.safe_load(path.read_text(encoding='utf-8'))
if config['model'] not in ('nanbeige-3b','qwen3-4b'):
    raise SystemExit('This teammate smoke recipe is limited to Nanbeige and Qwen3-4B.')
config['training'].update(epochs=None,max_steps=2,gradient_accumulation=2,checkpoint_steps=1)
config['data'].update(context=16384,validation_per_kind=1)
config['execution'].update(max_hours=1.)
path.write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
print('Two-step recipe written. Review config.yaml, then prepare. No GPU work started.')
