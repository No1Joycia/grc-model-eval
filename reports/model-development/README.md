# Model-development results — December 10, 2026

Evaluate **final Nanbeige** next with the teammate full benchmark. Keep base NMC
as its reference; none of the tested NMC recipes met the expansion gate. These
are small DEV selection results, not independent full-benchmark scores.

F means targeted flowgraph-edit tasks passed / attempted. A means complete
agent-workflow tasks passed / attempted. Each task used one attempt.

| Model / recipe | F (10 tasks) | A (6 tasks) |
| --- | --- | --- |
| Nanbeige base | 0/10 | 0/6 |
| Nanbeige final core, 308 updates | 3/10 | 3/6 |
| NMC base | 4/10 | 5/6 |
| NMC original mixed, 307 updates | 2/10 | 3/6 |
| NMC gentle mixed, 50 updates | 1/10 | 3/6 |
| NMC Q&A only, 50 updates | 2/10 | 5/6 |
| NMC efficient mixed, 50 updates | 0/10 | 3/6 |

Nanbeige's saved base/final selection and serving metadata match: Q8_0, 65,536
context, thinking disabled and temperature 0.6. The final candidate still has
six F cap failures and three A cap failures, with zero invalid tool calls.
All 20 knowledge responses completed without length truncation; 18 need judge
review and two use rules. Formal human grading is pending; no knowledge accuracy
score is claimed.

Final Nanbeige trained on 2,461 eligible core Q&A + trace conversations, excluding
optional recovery training. Held-out Q&A loss decreased 1.5199 → 1.1131 and trace
loss 0.6060 → 0.3008. These losses measure likelihood, not task success.
Training context was 16,384; serving context was 65,536. Those are separate settings.

The NMC pilots were actual fine-tuning runs. Q&A-only retained the A pass count
but lost two F passes. No tested candidate preserved baseline DEV performance
and met the prospective gate, so no expanded final NMC run was commissioned.
This rejects these recipes under this budget; it does not establish that NMC
cannot be fine-tuned. Lower loss did not justify a longer run.

[metrics.json](metrics.json) records aggregates, hashes and evidence identities.
The [model manifest](../../models/final-nanbeige/manifest.json) identifies final
exports. Private evidence is under `grc-finetune/hyperstack-runs/final-round-v1/`
and `grc-finetune/hyperstack-runs/validation-v1/nanbeige-dev/` in Drive. The
[artifact index](https://drive.google.com/file/d/1C6Jf-WSBFClYwXvH2_22rKVZIUIksmVL/view)
requires authorized access. Raw answers, episodes and training releases stay private.

The synthetic reusable-pipeline smoke models are engineering fixtures, distinct
from the final Nanbeige quality candidate. See the separate
[software qualification report](../pipeline-validation/README.md).
