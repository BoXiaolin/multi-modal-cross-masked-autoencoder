# MoCA: cross-masked pre-training on three physiological channels

Self-supervised pre-training for multi-modal wearable and CGM time series, following
the cross-masked autoencoder of Ryu et al. (2025). A masked autoencoder is trained to
reconstruct 24-hour windows of continuous glucose, heart rate and a stress index from
a 25% visible subset, with the three channels masked independently of one another.

The encoder learned here is intended as a starting point for downstream clinical tasks;
the downstream code is not part of this repository.

## Why cross-modality masking

A standard masked autoencoder on multi-channel data masks a timestep across every
channel at once. The reconstruction then has no simultaneous observation to lean on and
the task reduces to temporal interpolation within each channel — which a model can solve
without ever relating the channels to each other.

Masking each channel on its own schedule removes that shortcut. At any masked patch in
the glucose channel, heart rate and stress are visible with probability 0.25 each, so
filling in the gap rewards the encoder for using them. The channels stay aligned in
time while being hidden at different times, which is the only configuration in which
cross-channel structure is forced into the loss rather than merely permitted.

## The three channels

| Index | Signal | Native resolution | Role |
|---|---|---|---|
| 0 | Continuous glucose, mg/dL | 5 min | primary signal |
| 1 | Heart rate, bpm | resampled to 5 min | autonomic activity, exertion |
| 2 | Stress index, unitless | resampled to 5 min | derived from heart-rate variability |

Each 24-hour window is 288 samples at 5-minute resolution, stacked as `(288, 3)`.

**Normalisation is done in preprocessing, not in this code.** The three channels live on
very different scales — glucose in the hundreds, heart rate in the tens, stress
unitless — and they share a single reconstruction loss. Without channel-wise
standardisation the loss is dominated by whichever channel has the largest variance and
the other two barely train. The arrays in the `.npz` are therefore expected to be
already standardised per channel.

Alignment matters as much as scaling. Heart rate and stress come from a wrist device
whose sampling is irregular, so both are resampled onto the glucose 5-minute grid
before windowing. Windows containing long gaps in any channel are dropped rather than
interpolated, since a long interpolated stretch in the visible 25% would teach the
model to reconstruct the interpolator.

## Architecture

```
(B, 288, 3)
  │
  ├─ channel-independent patching: 288 → 72 patches of length 4, per channel
  │                                → 3 × 72 = 216 tokens
  ├─ shared linear patch embedding → d_model = 128
  ├─ 2-D sin-cos positional encoding: half the dimensions index the patch
  │     position in time, half index which channel the token came from
  ├─ CLS token prepended
  │
  ├─ cross-modality mask: an independent permutation per (sample, channel);
  │     each channel keeps exactly 18 of its 72 patches
  │
  ├─ ENCODER  4 blocks, 8 heads, d = 128   (visible tokens and CLS only)
  │
  ├─ mask tokens reinserted, order restored
  ├─ decoder positional encoding re-added
  │
  ├─ DECODER  2 blocks, 4 heads, d = 64
  └─ linear head → patch of length 4
```

Two details worth naming:

**The positional encoding is two-dimensional.** Splitting the embedding between a
temporal index and a channel index lets the model distinguish "glucose at 3am" from
"heart rate at 3am" while keeping the temporal part shared across channels. A single
1-D encoding over the flattened 216 tokens would make the channel boundary something
the model has to infer from position arithmetic.

**The decoder is deliberately small** — 2 blocks at dimension 64 against the encoder's
4 at 128. The representation is what gets kept, so the decoder is given just enough
capacity to reconstruct, which pushes the work into the encoder.

## Reconstruction loss

The default (`--loss_type all`) computes mean squared error over **every** patch, masked
and visible alike, rather than over masked patches only as in the original MAE
formulation. The flag exists because the choice matters and the right one is empirical:

| `--loss_type` | Loss |
|---|---|
| `all` | MSE over all patches (default) |
| `masked` | MSE over masked patches only, the standard MAE objective |
| `weighted` | `masked_weight · L_masked + visible_weight · L_visible` |

Reconstructing visible patches is not free of information — the patch embedding is
shared and lossy, so a visible patch still has to be recovered through the bottleneck —
but it is an easier objective, and optimising it alongside the masked term risks
spending capacity on copying rather than on inference. `weighted` is the knob for
trading these off; the ablation belongs in the downstream evaluation, not here.

## Usage

```bash
python moca_pretrain.py \
    --train_data path/to/train.npz \
    --val_data   path/to/val.npz \
    --save_dir   ./moca_checkpoints
```

### Expected data format

Each `.npz` holds one array:

| Key | Shape | Dtype | Notes |
|---|---|---|---|
| `features` | `(N, 288, C)` with `C ≥ 3` | float | channels 0, 1, 2 are read as glucose, heart rate, stress; any further channels are ignored. **Already standardised per channel.** |

No labels are needed — the objective is reconstruction.

### Options that change the experiment

| Flag | Default | |
|---|---|---|
| `--mask_ratio` | 0.75 | fraction of patches hidden, per channel |
| `--patch_len` | 4 | 288 / `patch_len` patches per channel |
| `--d_model` / `--enc_layers` / `--n_heads` | 128 / 4 / 8 | encoder |
| `--dec_dim` / `--dec_layers` / `--dec_heads` | 64 / 2 / 4 | decoder |
| `--loss_type` | `all` | see above |
| `--no_cls_token` | — | drop the CLS token and pool instead |
| `--epochs` / `--batch_size` / `--lr` | 1500 / 50 / 5e-4 | cosine decay with 50 warmup epochs |
| `--patience` | 30 | early stopping on validation loss |
| `--resume` | — | checkpoint to continue from |

## Reference

Ryu et al., *MoCA: Multi-modal Cross-masked Autoencoder for Digital Health
Measurements* (2025).

## Notes on this implementation

Two things differ from a direct transcription of the paper and are called out so that
anyone reading the code is not misled:

- The loss defaults to all patches rather than masked patches only, as described above.
- Masking is drawn with one batched `argsort` over `(B, C, P)` rather than a Python loop
  over samples and channels. The two are equivalent — each `(sample, channel)` pair gets
  an independent permutation and keeps the first `⌊P(1−r)⌋` indices — but the loop issued
  `B × C` separate sorts per batch, which at batch 256 and three channels is 768 kernel
  launches for work one call does.
