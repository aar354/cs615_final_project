# CholecSeg8k U-Net Experiments

This project evaluates a compact U-Net  and a lightweight
class-interaction extension for CholecSeg8k. The data,
loss, metrics, optimizer, split, and validation-based checkpoint selection stay
identical between models.

## Research question

> Does image-specific interaction between class representations improve
> U-Net segmentation of visually related anatomy and instruments on unseen
> surgery videos?

## Models

Both models share the same 32-64-128-256 channel encoder, bottleneck, and
decoder. The class-interaction head operates on the final decoder features:

```text
B × 32 × H × W       final decoder features
B × 13 × H × W       preliminary class probabilities
B × 13 × 32          probability-weighted class tokens
B × 13 × 13          learned directed class relationships
B × 13 × 32          relationship-refined class tokens
B × 32 × H × W       class context broadcast to pixels
B × 13 × H × W       final segmentation logits
```


## Fixed experimental controls

- Dataset: CholecSeg8k `
- Video split: 11 training, 3 validation, and 3 test videos.
- Train: `video01`, `video09`, `video12`, `video20`, `video25`, `video26`,
  `video27`, `video28`, `video37`, `video43`, `video48`.
- Validation: `video18`, `video24`, `video35`.
- Test: `video17`, `video52`, `video55`.
- Input: `256 × 256`; aligned horizontal flip and mild color jitter.
- Loss: weighted cross-entropy plus multiclass Dice loss.
- Optimizer: AdamW with initial learning rate `1e-3`.
- Selection: highest validation macro foreground Dice, patience 7.
- Physical and effective training batch: 8 for both models.

The completed U-Net baseline reached validation Dice 0.4945 and test foreground
Dice 0.3984 / IoU 0.3192. Its artifacts remain under
`outputs_11_3_3/checkpoints/unet` and `outputs_11_3_3/results/unet`.

## Setup and verification

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

Prepared metadata is in `outputs_11_3_3`. Regenerate it if the dataset moves,
then confirm `split.json` still contains the exact fixed video lists above.

## Train locally

Set `DATASET_PATH` to the CholecSeg8k root and run:

```bash
python -m scripts.train \
  --model class_interaction_unet \
  --data-root "$DATASET_PATH" \
  --output-dir outputs_11_3_3 \
  --run-dir outputs_11_3_3/checkpoints/class_interaction_unet \
  --epochs 40 \
  --patience 7 \
  --batch-size 8 \
  --accumulation 1 \
  --workers 0
```

The run writes `last.pt`, `best.pt`, `config.json`, and `history.json` after
each epoch. Rerunning the same command automatically resumes `last.pt`.


```bash
python -m scripts.train \
  --model class_interaction_unet \
  --data-root "$DATASET_PATH" \
  --output-dir outputs_11_3_3 \
  --run-dir outputs_11_3_3/checkpoints/class_interaction_unet \
  --epochs 40 \
  --patience 7 \
  --batch-size 8 \
  --accumulation 1 \
  --workers 2 \
  --resume outputs_11_3_3/checkpoints/class_interaction_unet/last.pt
```

## Evaluate the selected checkpoint once

```bash
python -m scripts.evaluate \
  --checkpoint outputs_11_3_3/checkpoints/class_interaction_unet/best.pt \
  --config outputs_11_3_3/checkpoints/class_interaction_unet/config.json \
  --results-dir outputs_11_3_3/results/class_interaction_unet \
  --comparison-samples \
    video52/frame_78_endo \
    video52/frame_191_endo \
    video17/frame_1984_endo \
    video55/frame_580_endo
```

Never tune the model after inspecting test results.

## Code organization

```text
surgical_seg/
    model.py          U-Net, class-interaction U-Net, and model factory
    data.py           dataset, fixed split, and transforms
    losses.py         weighted cross-entropy plus Dice loss
    metrics.py        shared dataset-level segmentation metrics

scripts/
    prepare_data.py
    train.py
    evaluate.py
```
