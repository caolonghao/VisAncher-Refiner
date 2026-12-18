# VisAnchor-Refiner

VisAnchor-Refiner segments retinal arteries and veins in RGB fundus photographs. A recurrent U-Net revisits the evolving vessel maps while retaining access to visual features from the original image.

This release contains the **ResEnc-M model, training objective and a runnable optimization step**. It starts from random weights. Datasets, trained checkpoints, RetSAM transfer experiments and cohort evaluation pipelines are outside this release.

## Quick start

Use Python 3.10 or newer in a fresh environment.

```bash
git clone https://github.com/caolonghao/VisAncher-Refiner.git
cd VisAncher-Refiner
python -m pip install -e '.[dev]'
python -m pytest -q
python examples/train_step.py
```

The example trains on synthetic crossing vessels for one step. The full model has 171,188,919 parameters. Allow several GB of memory for training.

### Forward pass

```python
import torch
from visanchor import VisAnchor

model = VisAnchor().eval()
# For trained predictions, load your own state dictionary before inference.
# model.load_state_dict(torch.load("model.pt", map_location="cpu", weights_only=True))
with torch.inference_mode():
    logits = model(torch.rand(1, 3, 256, 256))
    artery, vein, vessel = logits.sigmoid().unbind(dim=1)
```

Use RGB floats in [0, 1] with shape `[B, 3, H, W]`. Use multiples of 128 with at least two spatial elements at the deepest level. The experiments used 512 × 512 patches. Each channel is an independent sigmoid so crossings can carry both labels.

## How refinement works

1. The eight-stage ResEnc-M backbone produces three initial logits and a 256-channel decoder feature map at 1/8 resolution.
2. A zero-initialized 1 × 1 projection maps these features to 512 channels once per image.
3. A shared five-level U-Net reads the three probabilities and adds the projection before its bottleneck. GroupNorm and LeakyReLU are used throughout the convolution blocks.
4. At each of five steps, artery and vein logits replace the previous estimates. The vessel probability is their soft union, `1 - (1 - pA)(1 - pV)`. The implementation evaluates the corresponding logit with log-sum-exp.

See [model.py](visanchor/model.py) for the decoder and recurrence. Use `resenc_m()` for the backbone alone, `VisAnchor(use_anchor=False)` for probability-only refinement, or `refiner_iterations` to vary the number of steps.

## Training on your data

The [example](examples/train_step.py) uses `deep_supervision=True`, which returns final logits, seven decoder scales (finest first) and all refinement logits. Pass this tuple to [refinement_loss](visanchor/loss.py) with binary targets of shape `[B, 4, H, W]`.

| Channel | Meaning |
| --- | --- |
| 0 | Artery |
| 1 | Vein |
| 2 | All vessels, including untyped vessels |
| 3 | Ignore mask, with 1 marking invalid pixels |

The loss combines masked BCE and batch Dice at each scale, increasing step weights proportional to the step index, and final Skeleton Recall weighted by 0.3. Skeletons are computed after eroding the valid region by two pixels. For faster training, compute `skeleton_targets` after augmentation in CPU workers and pass the resulting tensor on the training device via `skeletons=`. Set `skeleton_weight=0` to disable this term.

The main experiment sampled cohorts evenly, mixing native crops (70%) and resized full views (30%). It used Nesterov SGD with momentum 0.99, weight decay 0.00003 and polynomial decay from 0.01 over 1.2 million patches. The example uses a single process with local batch Dice. Reproducing the study requires the original splits, augmentations, distributed training and evaluation protocol.

## Acknowledgments and license

The backbone uses [dynamic-network-architectures](https://github.com/MIC-DKFZ/dynamic-network-architectures) and follows the [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) ResEnc design. The recurrent architecture builds on RRWNet (Morano et al., 2024). Skeleton supervision follows Skeleton Recall (Kirchhoff et al., 2024).

Code is released under [Apache-2.0](LICENSE). Dependencies retain their respective licenses.
