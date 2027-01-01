# Self-Supervised Learning

A collection of self-supervised vision-learning experiments built with PyTorch, PyTorch Lightning, Lightly, and timm.

The repository explores student-teacher and contrastive learning methods on CIFAR-10 and is intended for research, experimentation, and learning. The implementations differ in maturity and are not all ready for production training.

## Implemented Experiments

| Directory | Method | Status |
| --- | --- | --- |
| `DINO/` | DINO-style student-teacher training with a ResNet-50 backbone | Experimental; checkpoint and linear-probe support should be verified before use |
| `MOCO/` | Momentum Contrast with a ResNet-18-like backbone | Experimental Lightning implementation |
| `SIMCLR/` | Contrastive SimCLR-style learning | Experimental implementation |
| `DINOV2/` | DINOv2-style ViT with DINO, iBOT, and KoLeo objectives | Under active development; incomplete masking/loss loop |

## Repository Layout

```text
DINO/       DINO training implementation
MOCO/       MoCo training implementation
SIMCLR/     SimCLR training implementation
DINOV2/     DINOv2 and iBOT implementation scaffold
data/       Downloaded CIFAR-10 data
lightning_logs/  Training logs and metrics
```

> **Note:** The data and log directories may be large and should not be committed to Git.

## Requirements

- Windows or Linux
- Python 3.10+
- PyTorch
- torchvision
- PyTorch Lightning
- Lightly
- timm

The project currently uses a local virtual environment in `.venv`.

## Setup

### PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision pytorch-lightning lightly timm
```

### Linux or macOS

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision pytorch-lightning lightly timm
```

## Running the Experiments

### DINO

```powershell
python DINO/dino.py
```

### MoCo

```powershell
python MOCO/moco.py
```

### SimCLR

```powershell
python SIMCLR/simclr.py
```

### DINOv2

The DINOv2 script is not currently complete and should not be considered runnable for a final experiment:

```powershell
python DINOV2/dinov2.py
```

## Dataset

CIFAR-10 is downloaded into `./data` by scripts that use `torchvision.datasets.CIFAR10`.

Default CIFAR-10 normalization values differ slightly between implementations. For comparable experiments, use the same augmentation, resize, crop, and normalization pipeline during training and evaluation.

## Model and Training Notes

### DINO Backbone Notes

- Uses a ResNet backbone and a projection head.
- Maintains a momentum-updated teacher network.
- Requires a student-teacher DINO loss.
- Training accuracy should be measured with a frozen-backbone linear probe or k-NN evaluation.

### MoCo Backbone Notes

- Uses query/key views and momentum updates.
- Supports training and validation hooks through PyTorch Lightning.
- The classifier and validation logic should be tested after changing the backbone or projection dimensions.

### SimCLR Training Notes

- Uses two augmented views of each image.
- Trains with the NT-Xent contrastive objective.
- Evaluation should use a frozen or fine-tuned downstream linear classifier.

### DINOv2 Scaffold Notes

The scaffold uses:

- A timm ViT-Small/16 backbone.
- Lightly's `MaskedVisionTransformer` wrapper.
- DINO image-level self-distillation.
- iBOT patch-level masking and self-distillation.
- KoLeo feature-spreading regularization.

The DINOv2 script still needs careful verification of:

- Random block-mask generation and patch indexing.
- Masked and unmasked Vision Transformer feature extraction.
- DINO and iBOT loss tensor shapes.
- Student gradients versus teacher `torch.no_grad()` blocks.
- EMA teacher and projection-head updates.
- Checkpoint saving and downstream linear-probe evaluation.

## Memory and Device Settings

Self-supervised ViT and ResNet experiments can consume substantial CPU or GPU memory. If a run fails with an allocator or out-of-memory error:

- Reduce the batch size.
- Reduce global and local crop sizes.
- Reduce the number of local views.
- Set `num_workers=0` for debugging on Windows.
- Avoid starting duplicate training processes.
- Prefer a CUDA-enabled GPU for ViT, iBOT, and 50-epoch experiments.

## Evaluation

For a fair representation-learning comparison:

1. Save the trained student backbone checkpoint.
2. Freeze all backbone parameters.
3. Train a small linear classifier on CIFAR-10 training features.
4. Report test accuracy for the frozen representations.
5. Optionally report k-NN accuracy as a second checkpoint-free probe.

Example checkpoint extension:

```python
torch.save(model.student_backbone.state_dict(), "checkpoint.pth")
```

No downstream accuracy should be claimed until a checkpoint and linear-probe or k-NN evaluation exist.

## Development Notes

- Run scripts from the repository root so relative paths such as `./data` resolve correctly.
- Add a `main()` guard when using Windows multiprocessing and `DataLoader(num_workers > 0)`.
- The existing `.gitignore` is selective and only tracks the intended source files.
- Training outputs and model checkpoints can be recreated and should generally remain untracked.

## License

License details have not been specified for this repository.
