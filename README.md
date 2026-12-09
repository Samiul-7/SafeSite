# SafeSite — AI-Based Workplace Safety Monitoring System

## Project Overview

SafeSite is a computer vision project designed to monitor workplace safety by detecting workers, personal protective equipment (PPE), and potential safety violations using deep learning.

The project compares two object detection models, YOLOv8n and YOLO11n, and uses the better-performing model to implement a video-based safety monitoring system.

**Key Results:**
- Best Test Precision: 84.73%
- Best Test mAP@50: 70.69%
- Video Processing Speed: 48.15 FPS
- Selected Model: YOLOv8n

## Problem Statement

Construction sites and industrial workplaces require workers to wear appropriate personal protective equipment to reduce the risk of accidents and injuries.

Manual safety monitoring can be time-consuming and may not consistently identify safety violations. This project explores how computer vision can assist workplace safety monitoring by automatically detecting protective equipment and potential violations from images and recorded videos.

## Project Objectives

- Detect workers and personal protective equipment.
- Identify missing helmets, masks, and safety vests.
- Fine-tune and compare YOLOv8n and YOLO11n.
- Evaluate object detection performance on unseen test images.
- Implement a video-based safety monitoring system.
- Analyze detected safety violations over time.

## Dataset

The project uses the [Construction Site Safety Image Dataset](https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow), which contains construction site images with bounding box annotations in YOLO format.

### Dataset Overview

| Property | Value |
|---|---|
| Original Images | 2,801 |
| Original Annotated Objects | 38,352 |
| Object Classes | 10 |
| Annotation Format | YOLO |
| Final Images After Cleaning | 2,761 |

### Dataset Distribution

| Split | Original Images | After Cleaning |
|---|---:|---:|
| Training | 2,605 | 2,565 |
| Validation | 114 | 114 |
| Testing | 82 | 82 |
| **Total** | **2,801** | **2,761** |

The original validation and testing sets were preserved.

### Object Classes

| Class ID | Class Name | Category |
|---:|---|---|
| 0 | Hardhat | Protective Equipment |
| 1 | Mask | Protective Equipment |
| 2 | NO-Hardhat | Potential Safety Violation |
| 3 | NO-Mask | Potential Safety Violation |
| 4 | NO-Safety Vest | Potential Safety Violation |
| 5 | Person | Worker |
| 6 | Safety Cone | Safety Equipment |
| 7 | Safety Vest | Protective Equipment |
| 8 | Machinery | Workplace Object |
| 9 | Vehicle | Workplace Object |

### Original Class Distribution

| Class | Training | Validation | Testing | Total |
|---|---:|---:|---:|---:|
| Hardhat | 3,145 | 79 | 110 | 3,334 |
| Mask | 1,651 | 21 | 28 | 1,700 |
| NO-Hardhat | 2,317 | 69 | 41 | 2,427 |
| NO-Mask | 3,097 | 74 | 79 | 3,250 |
| NO-Safety Vest | 3,962 | 106 | 90 | 4,158 |
| Person | 9,532 | 166 | 174 | 9,872 |
| Safety Cone | 3,366 | 44 | 92 | 3,502 |
| Safety Vest | 3,033 | 41 | 61 | 3,135 |
| Machinery | 5,247 | 55 | 44 | 5,346 |
| Vehicle | 1,545 | 42 | 41 | 1,628 |
| **Total** | **36,895** | **697** | **760** | **38,352** |

These annotation counts represent the original dataset before overlap removal.

## Data Preprocessing

The following preprocessing and data quality checks were performed:

- Inspected dataset structure and annotation files.
- Verified image and annotation file correspondence.
- Analyzed object class distributions.
- Checked for invalid class identifiers and bounding box coordinates.
- Identified empty annotation files.
- Visualized ground-truth bounding boxes.
- Checked filename-based overlap between dataset splits.
- Removed overlapping training images and their corresponding annotations.
- Created the YOLO dataset configuration file.

### Data Quality Results

| Quality Check | Before Cleaning | After Cleaning |
|---|---:|---:|
| Images Without Labels | 0 | 0 |
| Labels Without Images | 0 | 0 |
| Invalid Annotations Detected | 0 | 0 |
| Train-Validation Filename Overlap | 6 | 0 |
| Train-Test Filename Overlap | 2 | 0 |
| Validation-Test Filename Overlap | 0 | 0 |
| Total Images | 2,801 | 2,761 |

A total of 40 training images and their corresponding annotations were removed because they shared original filenames with validation or test images.

Empty annotation files were retained as background examples. The overlap check was based on original filenames rather than a comprehensive image similarity analysis.

## Project Pipeline

```text
Construction Site Safety Dataset
              |
    Exploratory Data Analysis
              |
    Data Quality and Cleaning
              |
    YOLO Dataset Configuration
              |
      Model Fine-Tuning
       /             \
   YOLOv8n         YOLO11n
       \             /
      Model Evaluation
              |
       Model Selection
              |
    Video-Based Monitoring
              |
     Safety Violation Analysis
```

## Models Implemented

### 1. YOLOv8n

YOLOv8n is a lightweight object detection model used to detect workers, protective equipment, workplace objects, and potential safety violations.

- Pretrained weights: `yolov8n.pt`
- Parameters: 3.13 million
- Computational complexity: 8.6 GFLOPs

### 2. YOLO11n

YOLO11n is a lightweight object detection model evaluated as an alternative to YOLOv8n, with fewer parameters and lower computational complexity.

- Pretrained weights: `yolo11n.pt`
- Parameters: 2.60 million
- Computational complexity: 6.4 GFLOPs

Both models were independently fine-tuned using the same cleaned dataset and training configuration.

## Training Configuration

| Hyperparameter | Value |
|---|---|
| Epochs | 20 |
| Batch Size | 16 |
| Image Resolution | 640 × 640 |
| Optimizer | Auto |
| Early Stopping Patience | 10 |
| Random Seed | 42 |
| Data Loading Workers | 2 |
| Pretrained Weights | Enabled |
| GPU | NVIDIA Tesla T4 |
| Ultralytics Version | 8.4.231 |

Image resizing, normalization, and augmentation were handled automatically by Ultralytics during training.

## Evaluation Metrics

The models were evaluated using the following metrics:

- **Precision:** Measures the correctness of positive object detections.
- **Recall:** Measures the ability to detect existing annotated objects.
- **IoU:** Measures the overlap between predicted and ground-truth bounding boxes.
- **mAP@50:** Mean Average Precision at an IoU threshold of 0.50.
- **mAP@50:95:** Mean Average Precision across IoU thresholds from 0.50 to 0.95.
- **Inference Time:** Measures model inference latency per image.

Training curves, confusion matrices, and sample predictions were also analyzed.

## Experimental Results

### Validation Performance

| Model | Precision (%) | Recall (%) | mAP@50 (%) | mAP@50:95 (%) |
|---|---:|---:|---:|---:|
| **YOLOv8n** | **91.20** | **64.90** | **74.30** | **41.10** |
| YOLO11n | 84.19 | 63.85 | 72.28 | 39.85 |

YOLOv8n achieved better performance across all four reported validation metrics.

### Test Performance

| Model | Precision (%) | Recall (%) | mAP@50 (%) | mAP@50:95 (%) |
|---|---:|---:|---:|---:|
| **YOLOv8n** | **84.73** | **64.74** | **70.69** | **38.37** |
| YOLO11n | 80.74 | 61.56 | 68.40 | 36.67 |

Both models were evaluated on the same held-out test set containing 82 images and 760 annotated objects.

### Class-Wise Test Performance

| Class | YOLOv8n mAP@50 (%) | YOLO11n mAP@50 (%) |
|---|---:|---:|
| Hardhat | **89.30** | 86.80 |
| Mask | **79.30** | 78.50 |
| NO-Hardhat | **50.80** | 48.70 |
| NO-Mask | 59.60 | **63.10** |
| NO-Safety Vest | **73.20** | 69.40 |
| Person | **78.80** | 76.10 |
| Safety Cone | **44.50** | 41.50 |
| Safety Vest | **85.10** | 81.30 |
| Machinery | **84.60** | 81.90 |
| Vehicle | **61.60** | 56.60 |

### Computational Performance

| Metric | YOLOv8n | YOLO11n |
|---|---:|---:|
| Parameters | 3,134,894 | **2,599,238** |
| GFLOPs | 8.6 | **6.4** |
| Training Time | **9.52 min** | 11.31 min |
| Test Inference Time | 6.65 ms | **5.36 ms** |

YOLO11n contains approximately 17.09% fewer parameters and achieved approximately 19.40% lower recorded inference latency than YOLOv8n.

However, YOLOv8n demonstrated better overall detection performance under the experimental configuration.

## Model Selection

**Selected Model: YOLOv8n**

YOLOv8n was selected for the final safety monitoring system based primarily on its stronger validation performance.

Its test results also showed higher precision, recall, mAP@50, and mAP@50:95 than YOLO11n.

Although YOLO11n achieved faster inference, YOLOv8n provided better detection performance while maintaining a practical processing speed.

## Safety Monitoring System

The selected YOLOv8n model was integrated into a video-processing pipeline using OpenCV.

The monitoring system performs the following tasks:

- Processes video frames individually.
- Detects workers and workplace objects.
- Identifies protective equipment.
- Highlights potential safety violations.
- Displays class names and confidence scores.
- Generates warning messages when violations are detected.
- Records frame-level violation statistics.
- Generates an annotated output video.

### Bounding Box Color Convention

| Color | Meaning |
|---|---|
| Red | Potential safety violations |
| Green | Personal protective equipment |
| Blue | Workers and other workplace objects |

### Monitoring Configuration

| Parameter | Value |
|---|---|
| Selected Model | YOLOv8n |
| Confidence Threshold | 0.25 |
| Inference Resolution | 640 × 640 |
| Video Processing Library | OpenCV |
| Video Encoding | FFmpeg |
| Hardware | NVIDIA Tesla T4 |

## Video Monitoring Results

The safety monitoring system was demonstrated using the `indianworkers.mp4` video provided with the Kaggle dataset.

### Input Video Information

| Property | Value |
|---|---|
| Resolution | 1280 × 720 |
| Original Frame Rate | 29.97 FPS |
| Duration | 21.62 seconds |
| Total Frames | 648 |

### Monitoring Performance

| Metric | Result |
|---|---:|
| Total Frames Processed | 648 |
| Frames with Detected Violations | 306 |
| Frames without Detected Violations | 342 |
| Violation Frame Percentage | 47.22% |
| Processing Time | 13.46 seconds |
| Processing Speed | 48.15 FPS |

### Detected Safety Violations

| Violation Type | Total Detections |
|---|---:|
| NO-Hardhat | 6 |
| NO-Mask | 53 |
| NO-Safety Vest | 283 |
| **Total** | **342** |

Missing safety vests represented the majority of detected violations in the demonstration video.

The recorded processing speed was higher than the original video frame rate, indicating that the monitoring pipeline can process this recorded video faster than its playback duration on the Tesla T4 GPU.

Processing time excludes final video conversion.

These statistics represent frame-level model detections rather than independently verified safety violations. Repeated detections of the same worker across consecutive frames are counted separately.

## Key Findings

- YOLOv8n outperformed YOLO11n across all reported aggregate validation and test detection metrics.
- YOLOv8n achieved higher test mAP@50 in nine out of ten object classes.
- Hardhat detection achieved the highest test mAP@50 of 89.30% using YOLOv8n.
- YOLO11n demonstrated lower computational complexity and faster inference.
- Potential safety violation classes remain challenging to detect, particularly NO-Hardhat and NO-Mask.
- The video monitoring pipeline successfully processed 648 frames at 48.15 FPS.
- The experiments demonstrate the trade-off between detection performance and computational efficiency.

## Technologies Used

- Python
- PyTorch
- Ultralytics YOLO
- OpenCV
- NumPy
- Pandas
- Matplotlib
- PyYAML
- FFmpeg
- Kaggle

## Repository Structure

```text
SafeSite/
├── 01-data-prep-yolo.ipynb
├── 02-yolov8.ipynb
├── 03-yolo11.ipynb
├── 04-safety-monitoring.ipynb
└── README.md
```

| Notebook | Description |
|---|---|
| [01-data-prep-yolo.ipynb](01-data-prep-yolo.ipynb) | Dataset understanding, EDA, quality checks, overlap removal, and dataset configuration |
| [02-yolov8.ipynb](02-yolov8.ipynb) | YOLOv8n training, validation, testing, and prediction visualization |
| [03-yolo11.ipynb](03-yolo11.ipynb) | YOLO11n training, validation, testing, and prediction visualization |
| [04-safety-monitoring.ipynb](04-safety-monitoring.ipynb) | Video-based safety monitoring, violation detection, and statistical analysis |

## How to Run

1. Clone or download this repository.
2. Import the notebooks into Kaggle.
3. Attach the Construction Site Safety Image Dataset.
4. Run the data preprocessing notebook.
5. Save the cleaned dataset output and attach it to both training notebooks.
6. Enable GPU acceleration and internet access.
7. Train and evaluate YOLOv8n and YOLO11n.
8. Save the trained YOLOv8n checkpoint.
9. Attach the trained checkpoint and original dataset to the safety monitoring notebook.
10. Run the monitoring notebook using a supported input video.

The notebooks were developed and executed in Kaggle. Dataset and model checkpoint paths are specific to the Kaggle environment and may require modification when reproducing the project.

Trained model weights, dataset files, and demonstration videos are not included in this repository.

## Limitations

- The validation and testing datasets contain relatively few images.
- Dataset overlap removal was based on filenames rather than comprehensive image similarity analysis.
- Class imbalance may affect detection performance.
- Moderate recall indicates that some potential safety violations may be missed.
- The system does not implement object tracking or unique worker identification.
- Frame-level violation counts do not represent unique safety incidents.
- Video monitoring statistics were not independently verified against manually annotated video ground truth.
- Mask requirements are treated as a demonstration rule and may differ between workplaces.
- Experiments were conducted using a single random seed and limited training configurations.
- The YOLOv8n validation results were collected at the end of training, while YOLO11n was evaluated in a separate validation run.
- Recorded processing speeds are specific to the experimental hardware and environment.

This project is an educational prototype and is not intended to replace professional workplace safety inspections.

## Future Improvements

- Implement object tracking using ByteTrack.
- Associate protective equipment with individual workers.
- Calculate worker-level PPE compliance rates.
- Improve detection of small and partially occluded objects.
- Evaluate performance across additional workplace environments.
- Improve safety violation detection through additional training and hyperparameter tuning.

## Conclusion

SafeSite demonstrates the application of deep learning and computer vision to automated workplace safety monitoring.

The project compares YOLOv8n and YOLO11n for multiclass object detection, with YOLOv8n achieving the strongest overall detection performance under the experimental configuration.

The selected model was successfully integrated into a video-based monitoring pipeline capable of identifying potential safety violations, generating visual warnings, and recording monitoring statistics.

The project provides practical experience in object detection, transfer learning, model evaluation, video processing, and applied computer vision.

## Dataset Attribution

This project uses the Construction Site Safety Image Dataset from Roboflow Universe, made available on Kaggle by Snehil Sanyal.

- [Kaggle Dataset](https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow)
- [Original Roboflow Dataset](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety)
- [Dataset License: CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The dataset was modified by removing 40 overlapping training images and their corresponding annotations. Original dataset ownership and attribution remain with the respective creators.

The demonstration video is not redistributed with this repository.

## Acknowledgements

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [Roboflow](https://roboflow.com/)
- [OpenCV](https://opencv.org/)
- [PyTorch](https://pytorch.org/)
- [Kaggle](https://www.kaggle.com/)