# Evaluation results

The [v3 blockchain report](../docs/research/GRC_Governed_Selective_Machine_Unlearning_for_Medical_AI_v3.pdf)
uses these preserved historical records:

| Evidence | Location | Source revision |
| --- | --- | --- |
| Corrected Stage 2 biased experiment, effective provenance, and epoch selection | [ml_stage2_bias/](ml_stage2_bias/) | `549d5ee` |
| Stage 3 before/after metrics, all three updated epochs, and selected epoch 3 | [ml_stage3_unlearning/](ml_stage3_unlearning/) | `549d5ee` |
| Exact RunPod portable handoff | [grc_cxr_001/handoff.json](grc_cxr_001/handoff.json) | `85f8f64` |
| Local EVM deployment, request, verification and completed audit | [grc_cxr_001_wsl_run2/](grc_cxr_001_wsl_run2/) | `1cafe54` |

New generated outputs are ignored by Git. Use a fresh directory for repeat
experiments or audits. Raw image files and checkpoints are stored separately.
The [README quick start](../README.md#minimal-end-to-end-grc-governance-demo)
uses the preserved handoff to create a new audit.

Stage 1 writes paired clean/marked metrics to `clean_seed_10/artifact_metrics.json`
here by default.

From the repository root:

```bash
python -m grc_unlearning.evaluate_artifact --config grc_unlearning/config/example_config.json
```

Use `--results-dir` to choose another output location. Historical baseline run
summaries remain under `medcoss/` with their original recorded paths intact.
