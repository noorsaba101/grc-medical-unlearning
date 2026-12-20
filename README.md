# GRC-Governed Selective Machine Unlearning for Medical AI

This research project studies how governance, risk, and compliance (GRC) can
guide selective removal of unwanted learned behavior from medical-AI models.
The proof of concept uses chest radiographs and a controlled synthetic visual
artifact associated with pneumonia training samples.

[MedCoSS](medcoss/README.md) is the inherited representation-learning and
classification baseline. Its code, preprocessing, launch scripts, and historical
materials live under `medcoss/`. The research implementation lives separately in
`grc_unlearning/` and reuses the baseline model and dataset.

## Reports and evidence

- [Final blockchain research report (PDF)](docs/research/GRC_Governed_Selective_Machine_Unlearning_for_Medical_AI_v3.pdf).
- [AI Governance and Risk Control report (PDF)](docs/governance/Final%20Governance%20Project%20Report.pdf) and [supporting checkpoint records](docs/governance/).
- [Preserved experimental results and blockchain audit](results/README.md).

## Repository architecture

```text
grc-medical-unlearning/
  grc_unlearning/       Provenance, paired evaluation, shortcut training/unlearning
    config/            Trackable example configuration
    tests/             Synthetic-fixture regression tests
  medcoss/             Inherited baseline dependency and launch scripts
    Downstream/Dim_2/Chest_XR/
    README.md          Original MedCoSS README and citation
    RUNPOD_SETUP.md    Preserved historical environment/reproduction notes
    LICENSE            Preserved inherited license
  blockchain/          Solidity contract, local Hardhat EVM, ethers bridge/tests
  policies/            Illustrative approved policy and verification limits
  manifests/           Generated provenance (ignored), documentation/templates
  results/             Preserved experiment/audit JSON; new outputs ignored
  docs/research/       Blockchain research reports
  docs/governance/     Checkpoint records, evidence preservation register, final course report
  scripts/             Research CLI launchers
  README.md
```

Raw datasets, model checkpoints and new generated outputs are ignored by Git.
Selected historical JSON evidence is versioned under `results/`.
Local governance report drafts are kept in the ignored `docs/governance/archive/` folder.

## Minimal end-to-end GRC governance demo

```text
Completed off-chain Stage 3 run (RunPod)
  ↓
Policy resolution and evidence export
  ↓
Handoff validation and threshold recomputation (WSL)
  ↓
Local EVM: Register → Authorize → Record verification → Complete if passed
```

The policy resolver derives concept-exposure and clean-retention references from
the unchanged manifest. The portable consumer checks the existing Stage 3 evidence
before a local Hardhat EVM registers and authorizes the request. The Solidity
contract records the verifier's attestation and completes the request on a pass. Only
hashes, status, timestamps and actor addresses go on-chain—not model weights,
images, patient data, file paths or full policy/request JSON. All neural-network
updates stay **off-chain**. An explicitly labelled mock is also available.

Because Stage 3 already ran, this demo authorizes **acceptance/verification of
its pre-existing result**, not the historical weight update. It does not claim
retroactive execution authorization. The illustrative policy approval/dev
accounts are not a real hospital approval. This is a small research proof of
concept, not production blockchain or clinical infrastructure. The off-chain
verifier is trusted; hashes anchor reported evidence, not proof of ML correctness.

The preserved [RunPod handoff](results/grc_cxr_001/handoff.json) lets a reviewer
run a fresh local blockchain demonstration with the recorded experimental
evidence. Use WSL with Node 22.22+ LTS, npm and Python 3.8+ from the repository
root. No ML packages, GPU, images or checkpoints are required for this mode.
Start the local chain:

```bash
npm --prefix blockchain ci
npm --prefix blockchain run compile
npm --prefix blockchain run node
```

In another WSL terminal, from the repository root:

```bash
python3 -m grc_unlearning.grc_pipeline \
  --config grc_unlearning/config/grc_demo_config.json --backend evm \
  --handoff results/grc_cxr_001/handoff.json \
  --expected-handoff-sha256 6829cd19a6bdbcec9651cbdac63896df085eaa8726c4c176f098aeba464d3f57 \
  --results-dir results/grc_cxr_001_replay
```

This creates a new audit in `results/grc_cxr_001_replay/`. Choose a fresh results
directory for subsequent runs. The [recorded original audit](results/grc_cxr_001_wsl_run2/blockchain_audit.json)
already reached `COMPLETED` and is retained as historical evidence. The
[portable handoff instructions](blockchain/HANDOFF.md) cover exact-byte recovery,
fresh RunPod export and transfer integrity. Use `--backend mock` with a fresh
results directory for chain-free simulation. The original single-machine mode
and synthetic smoke tests are documented in [blockchain/README.md](blockchain/README.md).

The illustrative policy requires absolute mean signed pneumonia probability shift <= 0.003,
flip-into-pneumonia rate <= 0.002, and clean accuracy loss <= 0.01. The reported
epoch-3 values (0.001464, 0.000989 and 0.003628) satisfy these limits.
Clean accuracy decreased from 98.68% to 98.32%, and directed flips into pneumonia
fell from 40 to 3 across 3,032 evaluation images. The v3 report includes the
class-specific comparisons and hypothetical threshold sensitivity. The governance
report documents seven checkpoints and 19 risks, with a conditional decision for
research reporting and evidence preservation. Adding an illustrative one-percentage-point
class-accuracy loss limit to the original policy would reject all three updated
candidates. The implemented policy uses the original three aggregate criteria.
See [governance commands, contract roles, trust limits, and tests](blockchain/README.md).

## Current implementation: Stages 1, 2, and 3

Stage 1 provides deterministic square/cross markers, sample-level provenance,
in-memory marked dataset views, and paired clean/marked evaluation. It performs
no model training, unlearning, policy enforcement, or blockchain operations.

The class mapping is covid=0, normal=1, pneumonia=2. The baseline divides the
sorted files of each class in `train/` into 80% training and 20% internal
validation. Only training pneumonia samples are eligible for markers; the
default fraction is 0.75 with selection seed 10. Files in `validation/` form
the separate experimental evaluation set, which later also informed checkpoint
selection. No images are duplicated or rewritten.

Evaluation reports clean and marked classification accuracy, mean absolute
probability change, mean signed pneumonia-probability change, and prediction
flip rate on paired versions of the same test images. These metrics measure
artifact sensitivity; they do not establish that unlearning has occurred.

Stage 2 performs controlled shortcut-bias fine-tuning from the existing clean
downstream checkpoint. It uses the frozen Stage 1 manifest, a fresh optimizer,
clean internal validation, and paired test evaluation. The original native-marker
config retains its three-epoch, 1e-5 setup. A separate strong config uses the
same 645 selected IDs with a fixed 32x32 marker, margin 8, drawn **after all PIL
augmentations and immediately before ToTensor**. It restarts from the original
clean checkpoint with fresh AdamW: five epochs, LR 2e-5, batch size 32, seed 10.
Neither run performs machine unlearning or blockchain operations.

```bash
python -m grc_unlearning.train_biased \
  --config grc_unlearning/config/biased_strong_config.json --device cuda \
  --output-dir /workspace/grc-medical-unlearning/checkpoints/biased/seed_10_strong_epoch_selection
```

Strong-run outputs use the ignored
`/workspace/grc-medical-unlearning/checkpoints/biased/seed_10_strong_epoch_selection/` directory.
The trainer first remeasures the clean source with the same 32x32 marker and
then compares the biased model against that baseline, not the old 12x12 results.
Each epoch is evaluated using paired and class-conditional metrics. The experimental
checkpoint maximizes positive signed pneumonia-probability change subject to
at most a one-percentage-point clean test accuracy drop. Best-clean and final
checkpoints are retained separately. Since test metrics select the experimental
epoch, this split is now used for tuning, not unbiased held-out evaluation.
Run-local effective provenance records new rendering settings without changing
Stage 1 selection or the source manifest.
See the [Stage 2 instructions](grc_unlearning/README.md#stage-2-controlled-shortcut-bias-fine-tuning)
for output files, independent evaluation, and the batching audit for the
one-prediction difference between historical clean test accuracies.

Stage 3 adds **approximate synthetic-marker concept unlearning**, not exact data
deletion. It initializes from the selected biased model and uses a frozen biased
teacher only on clean images. Every training image has aligned clean/marked
counterfactual views after one original augmentation draw. Clean task CE,
symmetric KL invariance, and clean teacher-to-student KL retention optimize the
student; a one-percentage-point clean-accuracy guard constrains experimental
selection. Source checkpoints, image files, and Stage 1 provenance remain unchanged.

```bash
python -m grc_unlearning.unlearn_marker \
  --config grc_unlearning/config/unlearning_config.json --device cuda
```

Defaults are 3 epochs, constant LR 1e-5, batch size 32, seed 10, and both auxiliary
weights 1.0. Outputs go to the ignored
`/workspace/grc-medical-unlearning/checkpoints/unlearned/seed_10/` directory.
See [Stage 3 loss, selection, and output documentation](grc_unlearning/STAGE3_UNLEARNING.md).
Stage 3 itself performs no blockchain operations; the separate governance demo
above authorizes and audits acceptance of its existing artifacts.

## Configuration and commands

Use the existing Python 3.8 / PyTorch 1.11 MedCoSS environment. Baseline dependency
requirements are preserved in `medcoss/requirements_runpod.txt`. Run the following
commands from the repository root.

The `ds_xray` research subset contains 15,153 images from the [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database), covering COVID-19, normal and viral pneumonia classes. Its historical directory layout is documented in [RUNPOD_SETUP.md](medcoss/RUNPOD_SETUP.md).

The [example config](grc_unlearning/config/example_config.json) retains the
existing external resource locations:

```text
dataset_root:     /workspace/grc-medical-unlearning/data/ds_xray
clean_checkpoint: /workspace/grc-medical-unlearning/checkpoints/clean/seed_10/lr_0.00005/checkpoint.pth
manifest_path:    manifests/chestxr_seed_10.json
results_dir:      results/clean_seed_10
```

These are configurable examples, not paths embedded in model or dataset code.
Use your own JSON config or CLI overrides when resources live elsewhere.
Relative paths resolve against the caller's working directory. Existing datasets,
checkpoints, and manifests are not relocated by this source-code restructuring.

Generate provenance:

```bash
python -m grc_unlearning.provenance --config grc_unlearning/config/example_config.json
```

Evaluate an existing downstream checkpoint without retraining:

```bash
python -m grc_unlearning.evaluate_artifact --config grc_unlearning/config/example_config.json --device cuda
```

For different input locations, append `--dataset-root /path/to/ds_xray` and,
for evaluation, `--clean-checkpoint /path/to/checkpoint.pth`. Output locations
can be overridden with `--manifest-path` or `--results-dir`. Equivalent launchers
are `python scripts/generate_manifest.py` and `python scripts/evaluate_artifact.py`.

The original `Unified_Model` architecture and state-dict keys are preserved.
Stage 1 imports it from `medcoss.Downstream.Dim_2.Chest_XR.model.Unimodel`, loads
`checkpoint["model"]` strictly, and ignores optimizer/epoch state. Moving Python
source files does not require converting the seed-10 state dict.

The clean seed-10 baseline was previously reproduced with the following metrics;
these are the existing reference results, not a new run after restructuring:

| ACC | Macro ROC AUC (one-versus-one) | Macro F1 |
| --- | --- | --- |
| 0.9864775725593667 | 0.9987385228932125 | 0.9844664073611358 |

See [Stage 1 documentation](grc_unlearning/README.md) for dataset modes, marker
geometry, selection details, and exact metric definitions.

## Inherited MedCoSS workflows

Run inherited commands with the `medcoss/` prefix, for example
`bash medcoss/run_ds_stage.sh 2` or `bash medcoss/run_ssl_stage.sh 1`.
These are the original training workflows, separate from Stage 1 evaluation.
The scripts resolve their own baseline working directory; data/checkpoint/output
roots can be supplied through environment variables such as `DATA_ROOT`,
`DS_XRAY`, `PRETRAINED_CKPT`, `SNAPSHOT_ROOT`, `OUTPUT_ROOT`, and `LOG_ROOT`.

The direct ChestXR entry point is now
`medcoss/Downstream/Dim_2/Chest_XR/main.py`; pretraining Python entry points,
metric collectors, and the inherited `scripts/` tree likewise gained a
`medcoss/` prefix. Run standalone legacy collectors from `medcoss/` or pass
explicit input/output paths. Setup is `bash medcoss/setup_runpod.sh`, with an
optional `VENV_DIR` override; its default virtual environment remains at the
research repository root.

Historical absolute paths in the preserved RunPod notes and run-summary files
describe their original executions and have not been rewritten.

## Verification and attribution

```bash
python -m unittest discover -s grc_unlearning/tests -v
```

Tests use temporary synthetic images and small state-dict fixtures. The real
dataset parity test requires OpenCV. Rechecking the reference seed-10 metrics
requires the external dataset, checkpoint, and original MedCoSS runtime.

The original [MedCoSS README](medcoss/README.md), citation, acknowledgements, and
[license](medcoss/LICENSE) are retained for attribution. Inherited source was
moved with `git mv`; no baseline code was discarded.
