# Watermark Detection Using CNN and EfficientNetB0

## Project Overview

This project focuses on **binary image classification** to identify whether an image contains a watermark.

The objective is to develop a deep learning model capable of distinguishing between two categories:

- **Watermark:** Images containing a watermark.
- **No-watermark:** Images without a watermark.

The project explores two different approaches to image classification: a custom Convolutional Neural Network (CNN) and Transfer Learning using the pretrained EfficientNetB0 architecture.

## Dataset

The dataset consists of images belonging to two classes:

- `watermark`
- `no-watermark`

The images were organized into separate training, validation, and test datasets.

**Dataset:** [Google Drive – Image Dataset](https://drive.google.com/file/d/1NT90fJDWVdwYRD0tHS4p1aJVHAMR2Bvr/view?usp=sharing)

## Methodology

### 1. Custom CNN Model

The first approach involved designing and implementing a Convolutional Neural Network (CNN) from scratch.

The model was trained on the prepared image dataset to learn visual patterns and distinguish between watermarked and non-watermarked images.

This model served as a baseline for evaluating the performance of the transfer learning approach.

### 2. Transfer Learning with EfficientNetB0

The second approach used **EfficientNetB0**, a pretrained convolutional neural network originally trained on the ImageNet dataset.

Transfer Learning was implemented using the following steps:

- Loading EfficientNetB0 with pretrained ImageNet weights.
- Removing its original classification head using `include_top=False`.
- Freezing the pretrained base model.
- Adding a custom classification head consisting of:
  - Global Average Pooling
  - Dropout
  - Dense output layer with Sigmoid activation
- Training the newly added classification layers for binary classification.

This initial stage is known as **Feature Extraction**.

### 3. Fine-Tuning

After Feature Extraction, Fine-Tuning was performed to improve the model's ability to recognize watermark-specific visual patterns.

The process involved:

- Unfreezing the last 30 layers of EfficientNetB0.
- Keeping the earlier layers frozen.
- Freezing Batch Normalization layers to preserve their pretrained statistics.
- Recompiling the model with a lower learning rate (`1e-5`).
- Continuing training on the dataset.

This allowed the model to adapt some of its pretrained features to the target classification task.

## Data Preprocessing and Optimization

Several techniques were used to improve training and model generalization.

### Data Augmentation

Data Augmentation was applied to introduce variations into the training images and help the model learn more robust visual features.

### Class Weighting

The training dataset contained an imbalance between the two classes.

To address this issue, class weights were calculated using Scikit-learn's `compute_class_weight` function and passed to the Keras `fit()` method.

This increased the contribution of the minority class to the training loss.

### Threshold Optimization

Since the model uses a Sigmoid output layer, its predictions are converted into binary labels using a classification threshold.

Instead of relying exclusively on the default threshold of 0.5, different threshold values were evaluated using the validation dataset.

The selected threshold was approximately:

`0.2689`

This threshold was selected by maximizing the F1-score of the `watermark` class on the validation dataset.

## Evaluation Metrics

The final Fine-Tuned model achieved the following validation results using the default threshold of 0.5:

| Metric | Value |
|---|---:|
| Accuracy | 74.14% |
| Precision (Watermark) | 79% |
| Recall (Watermark) | 65% |
| F1-score (Watermark) | 72% |

After threshold optimization, the following results were obtained for the `watermark` class:

| Metric | Value |
|---|---:|
| Selected Threshold | 0.2689 |
| Precision | 66.74% |
| Recall | 80.58% |
| F1-score | 73.01% |

Lowering the classification threshold increased the Recall of the watermark class, allowing the model to identify more watermarked images at the cost of a higher number of false positives.

**Note:** These results are based on the validation dataset and should not be interpreted as final test performance.

## Technologies and Libraries

- Python
- TensorFlow
- Keras
- EfficientNetB0
- NumPy
- Scikit-learn
- Matplotlib
- Google Colab

## Conclusion

This project demonstrates the application of deep learning techniques to watermark detection through binary image classification.

By comparing a custom CNN with a pretrained EfficientNetB0 model, the project explores the benefits of Transfer Learning and Fine-Tuning for image recognition tasks.

Additional techniques, including Data Augmentation, Class Weighting, and Threshold Optimization, were incorporated to improve the model's ability to identify watermarked images.

The results highlight the importance of evaluating classification models beyond accuracy, particularly when the primary objective is to detect a specific class with a high Recall.