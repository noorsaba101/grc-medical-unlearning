# GRC-Governed Selective Machine Unlearning for Medical AI

This research project investigates how governance, risk and compliance (GRC) can
guide the selective removal of unwanted learned influence from medical AI models.
The proof of concept uses a chest-radiograph classifier trained to associate a
controlled synthetic marker with pneumonia. Selective concept unlearning then
reduces reliance on the marker while assessing retained classification utility.

The two course projects share this implementation and experimental evidence:

- **Blockchain research:** connects GRC policy, training-data provenance,
  selective unlearning, quantitative verification and blockchain-based auditing.
- **AI Governance and Risk Control:** applies lifecycle governance to the evolving
  research, documents risks and evidence, and reassesses acceptance decisions as
  technical findings emerge.

## Contents

- [Reports and evidence](#reports-and-evidence)
- [Key findings](#key-findings)
- [Technical workflow](#technical-workflow)
  - [Stage 1: Provenance and paired evaluation](#stage-1-provenance-and-paired-evaluation)
  - [Stage 2: Controlled shortcut-bias fine-tuning](#stage-2-controlled-shortcut-bias-fine-tuning)
  - [Stage 3: Selective concept unlearning](#stage-3-selective-concept-unlearning)
  - [Blockchain verification and audit](#blockchain-verification-and-audit)
- [AI governance and risk control](#ai-governance-and-risk-control)
- [Setup and reproduction](#setup-and-reproduction)
  - [Minimal end-to-end GRC governance demo](#minimal-end-to-end-grc-governance-demo)
  - [ML environment and external resources](#ml-environment-and-external-resources)
- [Repository architecture](#repository-architecture)
- [Verification and attribution](#verification-and-attribution)

## Reports and evidence

- [Final blockchain research report (PDF)](docs/research/GRC_Governed_Selective_Machine_Unlearning_for_Medical_AI_v3.pdf)
- [AI Governance and Risk Control report (PDF)](docs/governance/Final%20Governance%20Project%20Report.pdf) and [supporting checkpoint records](docs/governance/)
- [Preserved experimental results and blockchain audit](results/README.md)

## Key findings

The corrected bias experiment increased directed prediction flips into pneumonia
from zero to 40 on the 3,032-image evaluation set. The selected unlearned model
reduced these flips to three, a reduction of 92.5%, with an overall clean accuracy
loss of 0.363 percentage points.

| Model | Clean accuracy | Directed flips into pneumonia |
| --- | ---: | ---: |
| Matched clean reference | 98.6478% | 0 |
| Selected biased model | 98.6807% | 40 |
| Selected unlearned model (epoch 3) | 98.3179% | 3 |

The selected model passed all three original GRC-CXR-001 verification criteria:

| Verification criterion | Observed | Policy limit |
| --- | ---: | ---: |
| Absolute mean signed pneumonia probability shift | 0.001464 | 0.003 |
| Flip-into-pneumonia rate | 0.000989 | 0.002 |
| Clean accuracy loss (fraction) | 0.003628 | 0.01 |

The recorded local blockchain audit reached `COMPLETED`. Class-specific review
identified a 1.657-percentage-point COVID-19 accuracy loss. If the original policy
had also required a maximum one-percentage-point accuracy loss per class, all
three updated candidates would have been ineligible. This hypothetical requirement
is assessed in the reports. The implemented policy uses the original three criteria.

The governance assessment supports **CONDITIONAL GO** for research reporting and
evidence preservation, with further review of class utility, source-use permissions,
independent evaluation and evidence trust required before broader acceptance.

## Technical workflow

[MedCoSS](medcoss/README.md) provides the inherited representation-learning and
classification baseline. Its code, preprocessing, launch scripts and historical
materials are in `medcoss/`. The selective-unlearning implementation is in
`grc_unlearning/`, using the existing baseline model and dataset.

### Stage 1: Provenance and paired evaluation

Stage 1 generates deterministic sample-level provenance, supports square and
cross markers drawn on in-memory image views, and evaluates paired clean and
marked images using the existing classifier.

The label mapping is COVID-19 = 0, normal = 1 and pneumonia = 2. The inherited
loader sorts files within each class in `train/` and splits them into 80%
model-update and 20% internal-validation samples. The separate `validation/`
folder supplies the experimental evaluation population. Only pneumonia
model-update images are eligible for the marker; the default selection fraction
is 0.75 with seed 10, yielding 645 selected images. Stored source images remain
unchanged.

The evaluator measures clean and marked accuracy, mean absolute probability
change, mean signed pneumonia probability change and prediction flip rates.
These paired measurements provide a reference for subsequent experiments.

See the [Stage 1 implementation and documentation](grc_unlearning/README.md).

### Stage 2: Controlled shortcut-bias fine-tuning

Stage 2 fine-tunes the clean downstream checkpoint using the fixed Stage 1
manifest, fresh optimizer, clean internal validation and paired evaluation.
The original native-marker experiment uses three epochs and learning rate 1e-5.
The corrected experiment uses the same 645 selected sample IDs and a fixed
32 × 32 marker with an eight-pixel margin, drawn after all PIL augmentations
and immediately before ToTensor. It restarts from the original clean checkpoint
with fresh AdamW, five epochs, learning rate 2e-5, batch size 32 and seed 10.

The trainer remeasures the clean source using the same effective marker geometry
and evaluates every candidate with paired and class-conditional metrics.
Experimental checkpoint selection maximizes positive signed pneumonia
probability change subject to a one-percentage-point clean accuracy loss limit.
Best-clean and final checkpoints are retained separately, and run-local effective
provenance records the updated marker rendering settings. The source manifest
and sample selection are preserved.

The evaluation population informed checkpoint selection, so it serves as
experimental tuning evidence. An independent holdout is needed to assess
generalization.

See the [Stage 2 instructions](grc_unlearning/README.md#stage-2-controlled-shortcut-bias-fine-tuning)
and [diagnosis of the initial experiment](grc_unlearning/STAGE2_DIAGNOSIS.md).

### Stage 3: Selective concept unlearning

Stage 3 performs approximate selective unlearning of the synthetic-marker
association, starting from the selected biased model. Each training image has
aligned clean and marked views generated from one augmentation draw. A frozen
biased teacher supplies clean-view retention targets.

The student minimizes clean-label cross-entropy, symmetric KL consistency between
the paired predictions and clean teacher-to-student KL retention. A
one-percentage-point clean accuracy guard constrains checkpoint selection.
The source checkpoints, original image files and Stage 1 provenance are preserved.
The experiment assesses approximate concept suppression, and patient-record
removal would require separate implementation and validation.

See the [Stage 3 loss, selection and output documentation](grc_unlearning/STAGE3_UNLEARNING.md).

### Blockchain verification and audit

The GRC policy resolver uses training provenance to derive the affected
concept-exposure and clean-retention references and link them to a specific
model and policy. Python computes verification criteria from the recorded
experimental evidence, and the local Ethereum-compatible Solidity contract
records the verifier's attestation through role-restricted state transitions.

```text
Completed off-chain Stage 3 run (RunPod)
  ↓
Policy resolution and evidence export
  ↓
Handoff validation and threshold recomputation (WSL)
  ↓
Local EVM: Register → Authorize → Record verification → Complete if passed
```

The recorded authorization concerns acceptance and verification of the
pre-existing Stage 3 result. The neural-network updates occur off-chain.
The blockchain records hashes, status, timestamps and actor addresses.
Medical images, model weights, patient data, file paths and full policy and
request records remain off-chain.

The local demonstration uses illustrative policy approval metadata and
researcher-controlled development accounts. Off-chain verification trusts the
recorded evidence, with the blockchain providing an auditable record of
acceptance. Independent human approval and independent validation of the
model results remain separate research requirements.

See [contract roles, verification commands and tests](blockchain/README.md).

## AI governance and risk control

The governance study uses the NIST AI Risk Management Framework (GOVERN, MAP,
MEASURE and MANAGE) and the course-based A.R.I.S.E. risk register. It follows the
technical work across seven assessment checkpoints and revisits the governance
decision when new experimental findings, model changes or policy requirements
affect the underlying evidence.

| Checkpoint | Technical and governance focus | Proposed research decision |
| --- | --- | --- |
| CP1 | Clean MedCoSS baseline, dataset and model documentation | CONDITIONAL GO for baseline review and planning |
| CP2 | Provenance and controlled marker preparation | CONDITIONAL GO for bias experiment planning |
| CP3 | Weak shortcut response and diagnosis | NO-GO for the initial candidate. CONDITIONAL GO for corrective planning |
| CP4 | Corrected marker geometry and biased checkpoint selection | CONDITIONAL GO for selective unlearning |
| CP5 | Unlearning effectiveness, intermediate epochs and class-specific performance | CONDITIONAL GO for verification and class review |
| CP6 | Original policy verification and role-based authorization | CONDITIONAL GO for transfer and audit |
| CP7 | Portable evidence handoff and blockchain audit | CONDITIONAL GO for evidence preservation and research reporting |

The cumulative assessment documents 19 risks and 55 evidence records. At CP7,
nine risks remain above the illustrative risk appetite, seven are within it and
three remain unassessed. The additional class-specific analysis demonstrates how
new evidence can lead to a revised acceptance requirement even after the original
policy has passed.

The [checkpoint assessments, cumulative risk registers and evidence preservation
register](docs/governance/) provide the supporting documentation. The
[five-page governance report](docs/governance/Final%20Governance%20Project%20Report.pdf)
consolidates the findings, remaining conditions and proposed research decision.

## Setup and reproduction

### Minimal end-to-end GRC governance demo

The preserved [RunPod handoff](results/grc_cxr_001/handoff.json) lets a reviewer
run a fresh local blockchain demonstration using recorded experimental evidence.
Use WSL with Node 22.22+ LTS, npm and Python 3.8+ from the repository root.
This mode requires no ML packages, GPU, medical images or model checkpoints.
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

This creates a new audit in `results/grc_cxr_001_replay/`. Use a fresh results
directory for repeat runs. The [original completed audit](results/grc_cxr_001_wsl_run2/blockchain_audit.json)
is preserved as historical evidence. If checkout line-ending conversion changes
the handoff digest, recover its original bytes as described in the
[portable handoff instructions](blockchain/HANDOFF.md).

Use `--backend mock` with a fresh results directory for chain-free simulation.
The same handoff instructions cover fresh RunPod export and transfer integrity.
The [blockchain README](blockchain/README.md) documents the original
single-machine mode and synthetic smoke tests.

### ML environment and external resources

Use the existing Python 3.8 / PyTorch 1.11 MedCoSS environment. The baseline
dependencies are listed in [requirements_runpod.txt](medcoss/requirements_runpod.txt).
The historical setup is documented in [RUNPOD_SETUP.md](medcoss/RUNPOD_SETUP.md).
The setup script is `bash medcoss/setup_runpod.sh`, with an optional
`VENV_DIR` override. Its default virtual environment is at the repository root.

The `ds_xray` research subset comprises 15,153 images from the
[COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database)
in the COVID-19, normal and viral pneumonia classes. Its historical directory
layout is documented in the RunPod setup guide. Reproducing the ML stages also
requires the external clean downstream model checkpoint and appropriate GPU
resources for training.

The [example config](grc_unlearning/config/example_config.json) uses the
following external resource locations:

```text
dataset_root:     /workspace/grc-medical-unlearning/data/ds_xray
clean_checkpoint: /workspace/grc-medical-unlearning/checkpoints/clean/seed_10/lr_0.00005/checkpoint.pth
manifest_path:    manifests/chestxr_seed_10.json
results_dir:      results/clean_seed_10
```

Use your own JSON config or CLI overrides if the resources live elsewhere.
Relative paths resolve against the caller's working directory. Run the ML
commands below from the repository root.

### Reproduce Stage 1: Provenance and evaluation

Generate provenance:

```bash
python -m grc_unlearning.provenance --config grc_unlearning/config/example_config.json
```

Evaluate an existing downstream checkpoint without retraining:

```bash
python -m grc_unlearning.evaluate_artifact --config grc_unlearning/config/example_config.json --device cuda
```

For different input locations, append `--dataset-root /path/to/ds_xray` and,
for evaluation, `--clean-checkpoint /path/to/checkpoint.pth`. Use
`--manifest-path` or `--results-dir` to override output locations. Equivalent
launchers are `python scripts/generate_manifest.py` and
`python scripts/evaluate_artifact.py`.

The original `Unified_Model` architecture and state-dict keys are preserved.
Stage 1 imports it from `medcoss.Downstream.Dim_2.Chest_XR.model.Unimodel` and
loads `checkpoint["model"]` strictly, ignoring optimizer and epoch state.

Previously recorded clean seed-10 baseline metrics:

| Accuracy | Macro ROC AUC (one-versus-one) | Macro F1 |
| ---: | ---: | ---: |
| 0.9864775725593667 | 0.9987385228932125 | 0.9844664073611358 |

### Reproduce Stage 2: Corrected bias experiment

```bash
python -m grc_unlearning.train_biased \
  --config grc_unlearning/config/biased_strong_config.json --device cuda \
  --output-dir /workspace/grc-medical-unlearning/checkpoints/biased/seed_10_strong_epoch_selection
```

The output directory contains the selected biased checkpoint and preserved
candidate evaluation and effective-provenance records. Use the
[Stage 2 documentation](grc_unlearning/README.md#stage-2-controlled-shortcut-bias-fine-tuning)
for the native-marker configuration, output files and batching investigation.

### Reproduce Stage 3: Selective concept unlearning

```bash
python -m grc_unlearning.unlearn_marker \
  --config grc_unlearning/config/unlearning_config.json --device cuda
```

Defaults are three epochs, constant learning rate 1e-5, batch size 32, seed 10,
and both auxiliary loss weights 1.0. Outputs go to the ignored
`/workspace/grc-medical-unlearning/checkpoints/unlearned/seed_10/` directory.
See the [Stage 3 documentation](grc_unlearning/STAGE3_UNLEARNING.md) for
configuration, evaluation and checkpoint selection. Export the resulting
evidence with the [RunPod-to-WSL handoff instructions](blockchain/HANDOFF.md)
to verify and audit a new run.

### Inherited MedCoSS workflows

The inherited training scripts are `bash medcoss/run_ds_stage.sh 2` for
ChestXR downstream training and `bash medcoss/run_ssl_stage.sh 1` for
the original pretraining workflow. The scripts resolve their own baseline
working directory. Data, checkpoint and output roots can be set via environment
variables including `DATA_ROOT`, `DS_XRAY`, `PRETRAINED_CKPT`, `SNAPSHOT_ROOT`,
`OUTPUT_ROOT` and `LOG_ROOT`.

The direct ChestXR entry point is `medcoss/Downstream/Dim_2/Chest_XR/main.py`.
Run standalone legacy collectors from `medcoss/` or pass explicit input and
output paths. Historical absolute paths in retained RunPod notes and run
summaries describe the original executions.

## Repository architecture

```text
grc-medical-unlearning/
  grc_unlearning/       Provenance, evaluation, shortcut training/unlearning, verification
    config/             Trackable example configurations
    tests/              Synthetic-fixture regression tests
  medcoss/              Inherited baseline model, data loaders and launch scripts
    Downstream/Dim_2/Chest_XR/
    RUNPOD_SETUP.md     Historical environment and reproduction notes
  blockchain/           Solidity contract, local Hardhat EVM, ethers bridge/tests
  policies/             Illustrative GRC policy and verification criteria
  manifests/            Generated provenance (ignored), documentation/templates
  results/              Preserved experimental and audit JSON
  docs/research/        Blockchain research reports
  docs/governance/      Checkpoints, risk and evidence registers, final governance report
  scripts/              Research CLI launchers
  GOVERNANCE_HANDOFF.md Shared research and governance handoff
  README.md
```

Raw datasets, model checkpoints and new generated outputs are ignored by Git.
Selected historical JSON evidence is versioned under `results/`.
Local governance report drafts are kept in the ignored
`docs/governance/archive/` folder.

## Verification and attribution

```bash
python -m unittest discover -s grc_unlearning/tests -v
```

The tests use temporary synthetic images and small state-dict fixtures. The
real dataset parity test requires OpenCV. Rechecking the reference seed-10
metrics requires the external dataset, checkpoint and original MedCoSS runtime.
See the [blockchain test instructions](blockchain/README.md) for contract tests.

The original [MedCoSS README](medcoss/README.md), citation, acknowledgements and
[license](medcoss/LICENSE) are retained for attribution.
