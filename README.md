# Fruit Detection with YOLOv8

A computer vision project that detects and classifies fruits in images 
using YOLOv8, built as part of a deep learning course assignment.

## What This Project Does

Given an image, the model draws bounding boxes around fruits and tells 
you what type of fruit it is. It can detect 5 types of fruits:
Apple, Avocado, Banana, Mango, and Orange.

## Why YOLOv8

I chose YOLOv8 because it's fast, accurate, and works well even with 
smaller datasets. Instead of training from scratch, I used a pretrained 
model (trained on COCO dataset) and fine-tuned it on my fruit dataset. 
This approach, called transfer learning, let me get strong results 
without needing millions of images or days of training.

## Dataset

- Source: Roboflow (fruit-detector2)
- 5 classes: Apple, Avocado, Banana, Mango, Orange
- Total images: ~2,690
- Split: 80% training / 10% validation / 10% test

One challenge I ran into early on was that some classes were missing 
from the validation and test splits entirely. I fixed this by 
redistributing all images randomly into proper 80/10/10 splits, which 
made a huge difference in the final results.

## Training Setup

| Setting | Value | Reason |
|---------|-------|--------|
| Model | YOLOv8n | Small and fast, good for this dataset size |
| Epochs | 100 | Model was still improving so needed full run |
| Image size | 640x640 | Standard YOLO resolution |
| Batch size | 16 | Fit well within T4 GPU memory |
| Early stopping | Disabled | First run stopped too early at epoch 13 |
| GPU | Tesla T4 (Google Colab) | Free GPU runtime |
| Training time | ~1.13 hours | |

## Results

The model ended up performing really well across all 5 classes:

| Metric | Score |
|--------|-------|
| Precision | 0.996 |
| Recall | 0.981 |
| mAP@50 | 0.994 |
| mAP@50-95 | 0.973 |

Per class breakdown:

| Class | Precision | Recall | mAP@50 |
|-------|-----------|--------|--------|
| Apple | 1.000 | 0.985 | 0.995 |
| Avocado | 0.995 | 1.000 | 0.995 |
| Banana | 0.986 | 1.000 | 0.995 |
| Mango | 1.000 | 0.928 | 0.990 |
| Orange | 1.000 | 0.990 | 0.995 |

The first training attempt only reached mAP50 of 0.654 because of the 
class imbalance issue in the splits. After fixing the dataset and 
running for 100 epochs the model jumped to 0.994.

## What Each Metric Means

- **Precision** — when the model says it found a fruit, how often is it right
- **Recall** — out of all the real fruits in the images, how many did it find
- **mAP@50** — overall detection quality requiring at least 50% box overlap
- **mAP@50-95** — stricter version requiring up to 95% overlap, measures how precise the boxes are



