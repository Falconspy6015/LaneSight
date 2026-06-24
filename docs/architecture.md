# LaneSight Architecture

Input Frame
     │
     ▼
Preprocessing
     │
     ▼
Semantic Segmentation Network
     │
     ▼
Binary Lane Mask
     │
     ▼
Post Processing
     │
     ▼
Lane Boundary Extraction

## Components

- Image Augmentation
- Encoder-Decoder Segmentation Network
- Lane Mask Generation
- Morphological Filtering
- Evaluation Metrics
