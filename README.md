# RobustCMR

A robust cross-modal retrieval model for remote sensing images.

## Introduction

This project implements cross-modal retrieval for remote sensing images, supporting multiple datasets including RSICD, RSITMD, UCM, Sydney, and NWPU.

## Features

- Multi-grained vision-language pre-training
- Support for various vision encoders (Swin Transformer, CLIP ViT)
- Support for BERT and RoBERTa text encoders
- Distributed training support

## Installation

```bash
pip install -r requirements.txt
```

## Project Structure

```
RobustCMR/
├── configs/           # Configuration files for different datasets
├── dataset/           # Dataset loading utilities
├── models/            # Model implementations
├── utils/             # Utility functions
├── accelerators/      # Training accelerators
├── run.py            # Main training script
├── train.sh          # Training shell script
└── optim.py          # Optimizer implementations
```

## Usage

### Training

```bash
# Train on RSITMD dataset
python run.py --task itr_rsitmd --output_dir output/your_experiment --dist gpu0 --MS 20

# Train with L2RM
python run.py --task itr_rsitmd_L2RM --output_dir output/L2RM_20 --dist gpu3 --MS 20
```

### Configuration

Before training, modify the configuration files in `configs/` to set:
- Dataset paths (`train_file`, `val_file`, `test_file`, `image_root`)
- Pre-trained model paths (`vision_config`, `text_encoder`)
- Training parameters (batch size, learning rate, etc.)

## Datasets

The project supports the following remote sensing image-text retrieval datasets:
- RSICD
- RSITMD
- UCM
- Sydney
- NWPU

## Models

- **Vision Encoders**: Swin Transformer, CLIP ViT
- **Text Encoders**: BERT, RoBERTa

## Requirements

- Python 3.8+
- PyTorch 1.10+
- transformers
- timm

## License

This project is for academic research purposes.

## Acknowledgment

This codebase is built upon [X-VLM](https://github.com/zengyan-97/X-VLM).
