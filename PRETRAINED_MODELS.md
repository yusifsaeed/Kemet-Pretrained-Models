# Pretrained Models — Experiment Summary

This document summarizes my pretrained-model experiments for the Kemet Egyptian monuments classification project.

## Training notebook

The full training and evaluation code is available in [`notebooks/egyptian-monuments-pretrained-training.ipynb`](notebooks/egyptian-monuments-pretrained-training.ipynb).

## Models

| Model | Pretrained model identifier |
|---|---|
| MaxViT Tiny | `maxvit_tiny_tf_224.in1k` |
| MobileViT Small | `mobilevit_s.cvnets_in1k` |

## Training strategies

- **Fine-tuned:** all model parameters were trainable during training.
- **Frozen:** the pretrained backbone was frozen, and only the classifier was trained.

## Test results

| Model | Mode | Test Accuracy | Test Macro-F1 |
|---|---|---:|---:|
| MaxViT Tiny | Fine-tuned | **96.83%** | **95.63%** |
| MaxViT Tiny | Frozen | 92.55% | 87.08% |
| MobileViT Small | Fine-tuned | 94.75% | 91.01% |
| MobileViT Small | Frozen | 88.40% | 82.74% |

## Model size and training time

| Model | Mode | Model size | Training time |
|---|---|---:|---:|
| MaxViT Tiny | Fine-tuned | 121.69 MB | 8.13 min |
| MaxViT Tiny | Frozen | 121.69 MB | 3.11 min |
| MobileViT Small | Fine-tuned | 19.85 MB | 3.18 min |
| MobileViT Small | Frozen | 19.85 MB | 1.64 min |

The model-size values are parameter-memory estimates from the experiment and may differ from the actual checkpoint file sizes.

## Conclusion

MaxViT Tiny with fine-tuning achieved the best test performance. MobileViT Small required substantially less model storage and training time, but its test scores were lower. Fine-tuning outperformed the frozen-backbone setup for both architectures.

