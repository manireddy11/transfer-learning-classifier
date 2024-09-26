# Transfer Learning Classifier

Fine-tune a pretrained **ResNet-18** on a custom image folder dataset with PyTorch.
The repo includes progressive unfreezing, evaluation metrics and a synthetic sample
dataset generator so you can run everything end-to-end.

## Project structure

```
configs/default.yaml          training configuration
scripts/make_sample_dataset.py generate a tiny synthetic dataset
scripts/train.sh              sample dataset -> train -> evaluate
src/transforms.py             train/eval image transforms
src/dataset.py                ImageFolder loading and train/val split
src/model.py                  ResNet-18 builder + freezing helpers
src/train.py                  training loop with staged unfreezing (CLI)
src/evaluate.py               accuracy, per-class report, metrics.json
tests/                        transforms, model and training smoke tests
```

## Quickstart

```bash
pip install -r requirements.txt

# 1. create a small synthetic dataset (no download needed)
python scripts/make_sample_dataset.py

# 2. train (freezes backbone, then unfreezes layer4 at epoch 5)
python -m src.train --config configs/default.yaml

# 3. evaluate the best checkpoint
python -m src.evaluate --checkpoint checkpoints/best.pt --output-dir results

# tests
pytest -q
```

## Using your own dataset

Arrange images as `data/my_dataset/<class_name>/*.jpg` and update
`data.root` in `configs/default.yaml`, or pass `--data-root`.

## Results

See [docs/experiments.md](docs/experiments.md) for the experiment log.

## License

MIT
