# Sparse 2-FWL VN-EGNN

This implementation adds a protein-only pocket-prediction backbone based on the
uploaded sparse higher-order equivariant virtual-node methodology.

## Architecture mapping

- Existing capped residue edges and explicit per-protein distance TopK edges
  (`k_p`) define the sparse pair set `P`; self-pairs are added.
- Pair features contain only invariant distance RBFs, `g_ij = RBF(d_ij)`.
- Triangle neighborhoods rank same-protein intermediate residues by distance from
  `k` to segment `(i, j)`, apply `triangle_cutoff`, and keep the closest `k_t`
  valid `(i, k, j)` states.
- Triangle messages update pair states, which are pooled back to residue states.
- Virtual-node features attend to residues in every sparse higher-order layer,
  but virtual-node coordinates are kept fixed during message passing.
- Final pocket centers are produced by a segmentation-guided equivariant
  attention readout over residue coordinates. Confidence is emitted as raw
  logits for the existing VN-EGNN-style confidence loss.

Sequence indices, chain identifiers, and pair-type indicators are not used in the
sparse pair set or in `g_ij`.

## Train

```bash
python src/train.py experiment=sparse_2fwl
python src/train.py experiment=sparse_2fwl_pdbbind2020
```

Dynamic sparse triangle construction is intentionally configured with
`model.compile=false`. The default memory-conscious configuration has approximately
1.4M trainable parameters:

- hidden dimension: 128
- sparse higher-order layers: 2
- pair distance TopK `k_p`: 16
- triangle neighborhood TopK `k_t`: 4
- triangle message chunk size: 8,192
- physical batch size: 1
- effective batch size: 4 through gradient accumulation
- precision: FP16 mixed precision

The older deeper coordinate-update configuration had larger parameter count,
larger triangle activations, and an iterative virtual-coordinate path that could
destabilize center learning. The current defaults keep the model within the
1.2M-1.7M capacity target and reduce GPU memory use.
