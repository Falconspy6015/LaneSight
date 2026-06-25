# LaneSight

LaneSight is a deep-learning based lane detection and semantic segmentation framework for autonomous navigation.

## Overview

The project performs pixel-wise lane segmentation from road-scene images and extracts lane boundaries for navigation applications.

## Features

- U-Net based semantic lane segmentation
- ResNet34 encoder backbone
- KITTI Road Detection dataset support
- Albumentations preprocessing pipeline
- Real-time inference pipeline
- Binary segmentation mask generation
- Lane overlay visualization
- IoU, Precision, Recall, F1 and Dice evaluation

## Dataset

- TuSimple Lane Dataset
- 10,000+ annotated road images

## Models

- U-Net
- DeepLabV3 (planned)

## Metrics

| Metric | Score |
|----------|----------|
| IoU | TBD |
| Precision | TBD |
| F1 Score | TBD |

## Roadmap

- [x] Dataset preparation
- [x] Augmentation pipeline
- [x] U-Net training
- [ ] DeepLabV3 comparison
- [ ] Real-time video inference

## Results

| Input | Prediction | Overlay |
|-------|------------|----------|
| ![](assets/input.png) | ![](assets/mask.png) | ![](assets/overlay.png) |

## Performance

| Metric | Score |
|---------|-------|
| IoU | **0.9904** |
| Precision | **0.9928** |
| Recall | **0.9976** |
| F1 Score | **0.9952** |
| Dice Score | **0.9952** |

Training Configuration

- Dataset: KITTI Road Detection
- Architecture: U-Net (ResNet34 Encoder)
- Optimizer: Adam
- Loss: Dice Loss + BCEWithLogitsLoss
- Epochs: 10
