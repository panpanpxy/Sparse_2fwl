# Sparse 2-FWL README

This document is the working README for the Sparse 2-FWL and coarse-to-fine
binding-site experiments in this repository. It covers data preprocessing,
single-stage Sparse 2-FWL training, coarse EGNN training, fine Sparse 2-FWL
training, and the matching evaluation commands.

The commands assume they are run from the repository root.

```bash
cd /path/to/vnegnn
export PROJECT_ROOT="$PWD"
export DATA_ROOT="$PROJECT_ROOT/data/data"
export WANDB_PROJECT="${WANDB_PROJECT:-vnegnn}"
export WANDB_ENTITY="<your-wandb-entity>"
```

If your datasets are stored somewhere else, replace `DATA_ROOT` in the commands
below. The code expects a dataset layout like:

```text
data/data/
  sc-pdb/
    raw/<complex_id>/protein.pdb
    raw/<complex_id>/ligand.*
    splits/train_ids_scpdb
    splits/valid_ids_scpdb
  coach420/
    raw/<complex_id>/...
    splits/test_ids_coach420
  holo4k/
    raw/<complex_id>/...
    splits/test_ids_holo4k
  pdbbind2020/
    raw/<complex_id>/...
    splits/test_ids_pdbbind2020
```

## What The Models Are

Sparse 2-FWL (`configs/model/sparse_2fwl.yaml`) is a single-stage, protein-only
pocket predictor. It builds a sparse pair set from residue-radius edges and
distance top-k pairs, applies triangle updates on sparse higher-order states,
pools back to residue states, and predicts virtual pocket centers with
segmentation-guided equivariant readout.

Coarse EGNN (`configs/model/coarse_egnn.yaml`) predicts whole-protein candidate
centers. `coarse_egnn_cluster` is the current proposal-oriented variant: it
predicts residue probabilities and turns them into center proposals through
clustering / non-maximum suppression.

Fine Sparse 2-FWL (`configs/model/coarse_to_fine_fine.yaml`) freezes or loads a
coarse proposal model, crops local residue neighborhoods around top coarse
proposals, and refines each proposal with a local Sparse 2-FWL refiner.

Stage 3 (`configs/model/coarse_to_fine_stage3.yaml`) jointly fine-tunes the
coarse-to-fine stack with adapters and ranking loss. It is included here as an
optional training command because it exists in the current project state; the
dedicated evaluation entry point is still the stage-2 fine-stage evaluator.

## Data Preprocessing

The preprocessing script loops over every dataset under `DATA_ROOT`, finds
`raw/` folders, and writes:

- `embeddings.npz`: ESM2 residue embeddings.
- `binding.npz`: residue-level labels, binding-site centers, ligand coordinates,
  residue depths, residue ids, and chain ids.

```bash
export DATA_ROOT="$PROJECT_ROOT/data/data"
export PYTHON=python
export ESM_DEVICE=cuda      # use cpu if no GPU is available
export ESM_BATCH_SIZE=1
export N_JOBS=8

bash scripts/process_data.sh
```

Equivalent per-dataset commands:

```bash
python scripts/generate_esm_embeddings.py \
  -p "$DATA_ROOT/sc-pdb/raw" \
  -j 1 \
  -b 1 \
  -d cuda \
  -o npz

python scripts/extract_binding_info.py \
  -p "$DATA_ROOT/sc-pdb/raw" \
  -j 8 \
  -t 4.0 \
  -b processes
```

Repeat the two per-dataset commands for `coach420`, `holo4k`, and `pdbbind2020`
if you do not want to use `scripts/process_data.sh`.

PyTorch Geometric graph caches are built lazily on the first train/eval run and
saved under each dataset's `processed/` directory. If you changed graph settings
or switched between Fibonacci-global and residue-only variants and want a clean
rebuild, add:

```bash
data.force_reload=true
```

## Training

All training commands save checkpoints under:

```text
logs/train/runs/<date_time>/checkpoints/
```

Use `last.ckpt` for the most recent epoch, or the saved `epoch_*.ckpt` selected
by the model checkpoint callback.

### 1. Train Single-Stage Sparse 2-FWL

scPDB training split:

```bash
python src/train.py \
  experiment=sparse_2fwl \
  data.root="$DATA_ROOT" \
  train_valid_split=scpdb
```

PDBBind2020 training split:

```bash
python src/train.py \
  experiment=sparse_2fwl_pdbbind2020 \
  data.root="$DATA_ROOT"
```

Useful memory overrides:

```bash
python src/train.py \
  experiment=sparse_2fwl \
  data.root="$DATA_ROOT" \
  data.batch_size=1 \
  trainer.accumulate_grad_batches=4 \
  trainer.precision=16-mixed
```

### 2. Train Coarse EGNN

Recommended proposal model (`coarse_egnn_cluster`):

```bash
python src/train.py \
  experiment=coarse_egnn_cluster \
  data.root="$DATA_ROOT"
```

Candidate-regression coarse model (`coarse_egnn`):

```bash
python src/train.py \
  experiment=coarse_egnn \
  data.root="$DATA_ROOT"
```

After training, set a checkpoint variable for later stages:

```bash
export COARSE_CKPT="$PROJECT_ROOT/logs/train/runs/<coarse_run>/checkpoints/last.ckpt"
```

### 3. Train Fine Sparse 2-FWL

Fine-stage training requires a trained coarse checkpoint. Pass it explicitly;
otherwise the placeholder `/path/to/coarse.ckpt` in the config will fail.

```bash
python src/train.py \
  experiment=fine_stage_sparse_2fwl \
  data.root="$DATA_ROOT" \
  model.coarse_ckpt_path="$COARSE_CKPT"
```

Useful fine-stage overrides:

```bash
python src/train.py \
  experiment=fine_stage_sparse_2fwl \
  data.root="$DATA_ROOT" \
  model.coarse_ckpt_path="$COARSE_CKPT" \
  fine_stage.top_k=8 \
  fine_stage.crop_radius=16.0 \
  fine_stage.freeze_coarse=true \
  trainer.precision=16-mixed \
  trainer.accumulate_grad_batches=4
```

After training, set:

```bash
export FINE_CKPT="$PROJECT_ROOT/logs/train/runs/<fine_run>/checkpoints/last.ckpt"
```

### 4. Optional: Train Stage-3 Coarse-To-Fine

Stage 3 initializes from both stage-1 coarse and stage-2 fine checkpoints.

```bash
python src/train.py \
  experiment=stage3_coarse_to_fine_sparse_2fwl \
  data.root="$DATA_ROOT" \
  model.coarse_ckpt_path="$COARSE_CKPT" \
  model.fine_ckpt_path="$FINE_CKPT"
```

Optional debugging override:

```bash
python src/train.py \
  experiment=stage3_coarse_to_fine_sparse_2fwl \
  data.root="$DATA_ROOT" \
  model.coarse_ckpt_path="$COARSE_CKPT" \
  model.fine_ckpt_path="$FINE_CKPT" \
  stage3.debug_gradient_flow=true
```

## Evaluation

### Evaluate Single-Stage Sparse 2-FWL

`src/eval.py` restores the model and data config from a W&B run id, then finds
the checkpoint from that run's checkpoint directory.

```bash
python src/eval.py \
  wandb_run_id="<SPARSE_RUN_ID>" \
  wandb_project="$WANDB_PROJECT" \
  wandb_entity="$WANDB_ENTITY" \
  ckpt_last=false
```

Use the last checkpoint instead of the best non-last checkpoint:

```bash
python src/eval.py \
  wandb_run_id="<SPARSE_RUN_ID>" \
  wandb_project="$WANDB_PROJECT" \
  wandb_entity="$WANDB_ENTITY" \
  ckpt_last=true
```

Outputs:

- `predictions_<dataset>.csv` in the Hydra evaluation run directory.
- DCA/DCC metrics logged to W&B.

### Evaluate Coarse EGNN

Local checkpoint evaluation for the recommended clustered proposal model:

```bash
python src/eval_coarse_stage.py \
  model=coarse_egnn_cluster \
  data.root="$DATA_ROOT" \
  ckpt_path="$COARSE_CKPT" \
  eval.run_name="coarse_egnn_cluster"
```

Local checkpoint evaluation for the candidate-regression coarse model:

```bash
python src/eval_coarse_stage.py \
  model=coarse_egnn \
  data.root="$DATA_ROOT" \
  ckpt_path="$COARSE_CKPT" \
  eval.run_name="coarse_egnn"
```

W&B run-id evaluation:

```bash
python src/eval_coarse_stage.py \
  wandb_run_id="<COARSE_RUN_ID>" \
  wandb_project="$WANDB_PROJECT" \
  wandb_entity="$WANDB_ENTITY" \
  ckpt_last=false \
  data.root="$DATA_ROOT"
```

Outputs are written to:

```text
outputs/eval_coarse_stage/<run_name>/metrics.json
outputs/eval_coarse_stage/<run_name>/crop_recall_summary.csv
```

Important coarse metrics:

- `crop_recall_top{4,8,16}_{4,8,12,16,20}A`
- `proposal_top16_16A_recall`
- `topM_dcc_4A`
- `topM_dca_4A`

### Evaluate Fine Sparse 2-FWL Pipeline

Pipeline mode uses coarse proposals and evaluates the refined fine predictions.

```bash
python src/eval_fine_stage.py \
  data.root="$DATA_ROOT" \
  coarse_ckpt_path="$COARSE_CKPT" \
  fine_ckpt_path="$FINE_CKPT" \
  eval.mode=pipeline \
  eval.run_name="fine_stage_sparse_2fwl"
```
Coarse-only mode evaluates the coarse proposals through the same metric code:

```bash
python src/eval_fine_stage.py \
  data.root="$DATA_ROOT" \
  coarse_ckpt_path="$COARSE_CKPT" \
  fine_ckpt_path="$FINE_CKPT" \
  eval.mode=coarse_only \
  eval.run_name="coarse_only"
```

Oracle crop mode uses ground-truth centers to build crops. This is useful for
debugging whether the fine model can refine a crop when proposal quality is not
the bottleneck.

```bash
python src/eval_fine_stage.py \
  data.root="$DATA_ROOT" \
  coarse_ckpt_path="$COARSE_CKPT" \
  fine_ckpt_path="$FINE_CKPT" \
  eval.mode=oracle_gt_crop \
  eval.run_name="oracle_gt_crop"
```

W&B run-id evaluation for the fine run:

```bash
python src/eval_fine_stage.py \
  wandb_run_id="<FINE_RUN_ID>" \
  wandb_project="$WANDB_PROJECT" \
  wandb_entity="$WANDB_ENTITY" \
  coarse_ckpt_path="$COARSE_CKPT" \
  data.root="$DATA_ROOT" \
  eval.mode=pipeline
```

Outputs are written to:

```text
outputs/eval_fine_stage/<run_name>/metrics.json
outputs/eval_fine_stage/<run_name>/per_protein_predictions.csv
outputs/eval_fine_stage/<run_name>/per_site_results.csv
```

Important fine-stage metrics:

- `test/dcc_top8_4A`, `test/dcc_top8_8A`, `test/dcc_top8_12A`
- `test/dca_top8_4A`, `test/dca_top8_8A`, `test/dca_top8_12A`
- `test/dcc_topM_4A`
- `test/dca_topM_4A`
- `test/crop_positive_residue_coverage`
- `eval/refine_delta_mean`
- `eval/confidence_var`

### Evaluate Stage 3

Stage 3 training is available through
`experiment=stage3_coarse_to_fine_sparse_2fwl`. The current dedicated fine-stage
evaluation script loads a `FineStageSparse2FWLWrapper` checkpoint, so use it for
stage-2 fine checkpoints. If you need stage-3 checkpoint evaluation, add a
stage-3-aware eval loader or evaluate through a W&B/restored config path after
verifying that the loader instantiates `Stage3CoarseToFineSparse2FWLWrapper`.

## Diagnostics

Sparse pair topology diagnostic:

```bash
python scripts/diagnose_sparse_pair_topology.py \
  --experiment sparse_2fwl \
  --data-root "$DATA_ROOT" \
  --train-valid-split scpdb \
  --splits valid coach420 holo4k pdbbind2020 \
  --output-csv outputs/sparse_pair_topology.csv
```

Useful overrides:

```bash
python scripts/diagnose_sparse_pair_topology.py \
  --experiment sparse_2fwl \
  --data-root "$DATA_ROOT" \
  --k-p 32 \
  --graph-cutoff 12 \
  --limit 100 \
  --output-csv outputs/sparse_pair_topology_debug.csv
```

## Common Hydra Overrides

Run offline without W&B network logging:

```bash
logger.wandb.offline=true
```

Reduce dataloader pressure:

```bash
data.num_workers=0 data.persistent_workers=false data.prefetch_factor=2
```

Force CPU for a quick config smoke test:

```bash
trainer.accelerator=cpu trainer.devices=1 trainer.precision=32 data.num_workers=0
```

Rebuild processed graph caches:

```bash
data.force_reload=true
```

Resume training from a checkpoint:

```bash
ckpt_path="/absolute/path/to/last.ckpt"
```

## Recommended End-To-End Flow

```bash
# 1. Preprocess raw complexes.
bash scripts/process_data.sh

# 2. Train a coarse proposal model.
python src/train.py experiment=coarse_egnn_cluster data.root="$DATA_ROOT"
export COARSE_CKPT="$PROJECT_ROOT/logs/train/runs/<coarse_run>/checkpoints/last.ckpt"

# 3. Evaluate coarse proposal coverage.
python src/eval_coarse_stage.py \
  model=coarse_egnn_cluster \
  data.root="$DATA_ROOT" \
  ckpt_path="$COARSE_CKPT" \
  eval.run_name="coarse_egnn_cluster"

# 4. Train fine Sparse 2-FWL with the coarse checkpoint.
python src/train.py \
  experiment=fine_stage_sparse_2fwl \
  data.root="$DATA_ROOT" \
  model.coarse_ckpt_path="$COARSE_CKPT"
export FINE_CKPT="$PROJECT_ROOT/logs/train/runs/<fine_run>/checkpoints/last.ckpt"

# 5. Evaluate the full coarse-to-fine pipeline.
python src/eval_fine_stage.py \
  data.root="$DATA_ROOT" \
  coarse_ckpt_path="$COARSE_CKPT" \
  fine_ckpt_path="$FINE_CKPT" \
  eval.mode=pipeline \
  eval.run_name="fine_stage_sparse_2fwl"
```
