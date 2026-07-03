# Parameter-Matched GNN Baselines

## Motivation

The original GAT, GCN, GAT+GCN, GCN2, SchNet, and EGNN baselines are substantially
smaller than VN-EGNN and EquiPocket. A comparison against the original small
baselines therefore mixes two effects:

1. architectural design, such as virtual nodes, heterogeneous message passing,
   and equivariant geometry; and
2. total learnable model capacity.

This pipeline scales only existing baseline capacity hyperparameters and finds
models close to the approximately 1.20M-parameter VN-EGNN target. It does not
change the baseline message-passing type, input graph, loss, prediction task, or
evaluation code.

## What Is Matched

The matching script instantiates the complete Hydra-configured
`EquiPocketWrapper` and counts parameters with the same convention used by
`src/utils/logging_utils.py`:

```python
total = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
non_trainable = total - trainable
```

Consequently, counts include the atom and bond embeddings, selected baseline
encoder, shared transformation layers, and prediction head.

The current baseline implementation exposes:

- hidden/message dimension: `model.backbone.out_features`
- GAT depth: `model.backbone.global_structure_kwargs.gat_depth`
- GCN depth: `model.backbone.global_structure_kwargs.gcn_depth`
- GAT+GCN depth: one fixed GAT layer followed by a searched number of GCN
  layers
- GCN2 depth: `model.backbone.global_structure_kwargs.gcn2_depth`
- SchNet interaction depth:
  `model.backbone.global_structure_kwargs.schnet_depth`
- EGNN depth: `model.backbone.global_structure_kwargs.egnn_depth`

The implementation uses `out_features` for both hidden and message width. There
is no independent message-dimension parameter, so the script reports the same
value in both columns instead of altering the architecture.

## Run Parameter Matching

Activate the same environment used for VN-EGNN training, then run:

```bash
export PROJECT_ROOT="$(pwd)"

python scripts/param_match_baselines.py \
  --target 1200000 \
  --write-configs \
  --json-output logs/parameter_matching_1p20m.json
```

The script uses Hydra to instantiate every candidate. For each encoder depth, it
binary-searches the hidden dimension because parameter count is monotonic in
width. It then selects the closest configuration across all searched depths.

Restrict the search when needed:

```bash
python scripts/param_match_baselines.py \
  --target 1200000 \
  --methods gat gcn egnn \
  --depths 2 3 4 5 6 \
  --min-hidden 64 \
  --max-hidden 768
```

`--write-configs` writes the measured results to:

```text
configs/experiment/equipocket_baselines_matched_1p20m/
```

Run the search in the final training environment before launching experiments.
Exact counts can differ slightly across PyTorch Geometric versions.

The same script can target the approximately 1.70M-parameter EquiPocket
capacity without code changes:

```bash
python scripts/param_match_baselines.py \
  --target 1700000 \
  --write-configs \
  --config-output-dir configs/experiment/equipocket_baselines_matched_1p70m \
  --json-output logs/parameter_matching_1p70m.json
```

## Example Output

The exact numbers are measured at runtime. A representative output has this
shape:

```text
Method | Target    | Hidden | Layers | Message | Total     | Trainable | Non-trainable | Abs. diff
-------+-----------+--------+--------+---------+-----------+-----------+---------------+----------
gcn    | 1,200,000 | 407    | 4      | 407     | ~1,200,000 | ~1,200,000 | 0             | small
gcn2   | 1,200,000 | 300    | 5      | 300     | ~1,200,000 | ~1,200,000 | 0             | small
gat    | 1,200,000 | 404    | 5      | 404     | ~1,200,000 | ~1,200,000 | 0             | small
gat_gcn| 1,200,000 | 477    | 3      | 477     | ~1,200,000 | ~1,200,000 | 0             | small
schnet | 1,200,000 | 354    | 2      | 354     | ~1,200,000 | ~1,200,000 | 0             | small
egnn   | 1,200,000 | 312    | 1      | 312     | ~1,200,000 | ~1,200,000 | 0             | small
```

The script also prints the exact Hydra overrides used for every selected model.

## Train Matched Baselines

The matched configs inherit the original EquiPocket baseline experiment. This
keeps the scPDB train/validation split, atom-level binding-site task, Dice loss,
Adam optimizer, validation-IoU checkpoint selection, 500 epochs, and test
dataloaders unchanged.

The repository data layout used in this project is `data/data`, so explicitly
set `data.root` when necessary:

```bash
DATA_ROOT=/data/pxy/vnegnn/data/data

python src/train.py experiment=equipocket_baselines_matched_1p20m/gat data.root="$DATA_ROOT"
python src/train.py experiment=equipocket_baselines_matched_1p20m/gat_gcn data.root="$DATA_ROOT"
python src/train.py experiment=equipocket_baselines_matched_1p20m/gcn data.root="$DATA_ROOT"
python src/train.py experiment=equipocket_baselines_matched_1p20m/gcn2 data.root="$DATA_ROOT"
python src/train.py experiment=equipocket_baselines_matched_1p20m/schnet data.root="$DATA_ROOT"
python src/train.py experiment=equipocket_baselines_matched_1p20m/egnn data.root="$DATA_ROOT"
```

Run all six with Hydra multirun:

```bash
python src/train.py -m \
  experiment=equipocket_baselines_matched_1p20m/gat,equipocket_baselines_matched_1p20m/gat_gcn,equipocket_baselines_matched_1p20m/gcn,equipocket_baselines_matched_1p20m/gcn2,equipocket_baselines_matched_1p20m/schnet,equipocket_baselines_matched_1p20m/egnn \
  data.root="$DATA_ROOT"
```

For lower-memory training without changing model capacity:

```bash
python src/train.py \
  experiment=equipocket_baselines_matched_1p20m/egnn \
  data.root="$DATA_ROOT" \
  data.batch_size=1 \
  trainer.precision=16-mixed \
  +trainer.accumulate_grad_batches=8
```

Gradient accumulation changes optimization batch behavior, so use the same
batch-size policy for all methods included in the final comparison.

## Evaluate DCC and DCA

Use the unchanged repository evaluation pipeline with each training run's W&B
run ID:

```bash
python src/eval.py \
  wandb_run_id="<RUN_ID>" \
  data.root="$DATA_ROOT" \
  trainer.devices=1 \
  trainer.strategy=auto
```

`src/eval.py` loads the model and data config from W&B, predicts binding-site
coordinates, and runs the existing DCC/DCA evaluation on COACH420, HOLO4K, and
PDBBind2020. Do not replace this with only `train.py test=True`; Lightning test
metrics are atom-level segmentation metrics, while the paper comparison uses
the DCC/DCA pipeline in `src/eval.py`.

## Comparison Protocol

For a capacity-controlled result:

1. Run `param_match_baselines.py` in the final environment.
2. Save the selected configs and JSON parameter-count report.
3. Train VN-EGNN and every matched baseline with the same random seeds and
   consistent optimization policy.
4. Run `src/eval.py` for every run.
5. Report parameter count, DCC, DCA, mean, and standard deviation across seeds.
6. Compare against both the original small baselines and the matched baselines.

The baseline models use EquiPocket's atom-level graph representation, while
VN-EGNN uses its residue-level heterogeneous graph. Replacing either datamodule
would change the task/input representation rather than only capacity, so this
pipeline preserves each existing baseline task and uses the shared DCC/DCA
evaluation whenever possible.
