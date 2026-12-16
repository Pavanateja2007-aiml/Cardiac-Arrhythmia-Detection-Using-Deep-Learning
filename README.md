# Cardiac Arrhythmia Detection Using Deep Learning

**An ECG-Based Multi-Class Cardiac Arrhythmia Classification System Using Six Deep Learning Architectures**

This research project investigates automated cardiac arrhythmia classification using Electrocardiogram (ECG) signals derived from the MIT-BIH Arrhythmia Database. Six deep learning architectures are implemented and evaluated to classify ECG heartbeat signals into five different categories.

The project compares 1D CNN, CNN–LSTM, BiLSTM, GRU, ResNet1D, and Transformer architectures using training accuracy, testing accuracy, precision, recall, F1-score, and ROC-AUC.

---

## Project Overview

Cardiac arrhythmia is a condition in which the heart beats irregularly, too quickly, or too slowly due to abnormalities in the electrical impulses controlling the heartbeat.

Electrocardiography (ECG) is a commonly used technique for recording the electrical activity of the heart. ECG signals contain important waveform components, including P-waves, QRS complexes, and T-waves, which provide information about cardiac electrical activity.

Traditional ECG interpretation requires medical expertise and can be time-consuming when analysing large numbers of recordings.

Deep learning techniques offer the ability to automatically extract meaningful features from ECG signals and identify different heartbeat patterns.

This project explores six deep learning architectures to investigate their effectiveness in automated five-class ECG heartbeat classification.

## Research Objectives

- Develop a deep learning-based ECG heartbeat classification system.
- Identify normal and abnormal heartbeat patterns.
- Implement six different deep learning architectures.
- Compare convolutional, recurrent, residual, and attention-based architectures.
- Evaluate classification performance using multiple metrics.
- Analyse training curves, confusion matrices, and ROC-AUC curves.
- Investigate the strengths and limitations of different architectures.

---

## Dataset Description

### MIT-BIH Arrhythmia Database

This research uses a preprocessed ECG heartbeat dataset derived from the **MIT-BIH Arrhythmia Database**, a widely used benchmark for ECG analysis and cardiac arrhythmia research.

The original database was developed through a collaboration between the Massachusetts Institute of Technology (MIT) and Beth Israel Hospital.

It contains annotated ambulatory ECG recordings that are used for developing and evaluating automated cardiac rhythm analysis systems.

**Official dataset source:**  
https://physionet.org/content/mitdb/1.0.0/

### Original MIT-BIH Database Characteristics

| Parameter | Description |
|---|---|
| Dataset name | MIT-BIH Arrhythmia Database |
| Data type | Electrocardiogram (ECG) |
| Number of recordings | 48 half-hour recordings |
| Number of subjects | 47 subjects |
| Recording duration | Approximately 30 minutes per recording |
| Sampling frequency | 360 Hz |
| ECG channels | 2 channels |
| Annotation | Expert-reviewed heartbeat annotations |
| Primary application | Arrhythmia detection and classification |

The original database contains raw ECG recordings and expert annotations. The model implementations in this repository use a preprocessed heartbeat-level CSV representation rather than directly processing the original raw recordings.

### Dataset Size Used in This Project

The experiments use two preprocessed CSV files:

- `mitbih_train.csv`
- `mitbih_test.csv`

The dataset contains 109,445 ECG heartbeat samples.

| Dataset | Number of Samples | Percentage |
|---|---:|---:|
| Training dataset | 87,554 | 80% |
| Testing dataset | 21,891 | 20% |
| **Total** | **109,445** | **100%** |

### Dataset Input Dimensions

| Parameter | Value |
|---|---|
| Total samples | 109,445 |
| Training samples | 87,554 |
| Testing samples | 21,891 |
| ECG sequence length | 187 |
| Input channels | 1 |
| Number of classes | 5 |
| Input format | Numerical ECG sequences |
| Output format | Class labels |

**Training input shape:**

`(87554, 187, 1)`

**Testing input shape:**

`(21891, 187, 1)`

Each ECG heartbeat sample contains 187 numerical signal values and a corresponding class label.

### Five Classification Categories

The dataset contains five heartbeat classification categories.

| Class Label | Category | Description |
|---|---|---|
| 0 | Normal | Normal heartbeat |
| 1 | Supraventricular | Supraventricular ectopic heartbeat |
| 2 | Ventricular | Ventricular ectopic heartbeat |
| 3 | Fusion | Fusion of ventricular and normal heartbeat |
| 4 | Unknown | Unclassifiable heartbeat |

### Testing Dataset Distribution

The saved classification reports contain the following distribution of testing samples:

| Category | Test Samples | Percentage |
|---|---:|---:|
| Normal | 18,117 | 82.76% |
| Supraventricular | 556 | 2.54% |
| Ventricular | 1,448 | 6.61% |
| Fusion | 162 | 0.74% |
| Unknown | 1,608 | 7.35% |
| **Total** | **21,891** | **100%** |

The dataset is highly imbalanced because Normal heartbeat samples account for most of the testing data.

For this reason, evaluating the models using only accuracy would not provide a complete picture of their classification performance. Macro precision, macro recall, macro F1-score, confusion matrices, and ROC-AUC are also considered.

### ECG Signal Characteristics

An ECG signal records the electrical activity of the heart during each cardiac cycle.

Its major waveform components include:

- **P-wave:** Represents atrial depolarization.
- **QRS complex:** Represents ventricular depolarization.
- **T-wave:** Represents ventricular repolarization.

Deep learning models can learn local waveform patterns and temporal relationships from ECG sequences to distinguish between different heartbeat categories.

---

## Data Preprocessing

The experiments use fixed-length ECG heartbeat segments prepared in CSV format.

Each input sample contains 187 numerical values representing an ECG heartbeat sequence.

The general preprocessing workflow includes:

1. Loading the preprocessed training and testing CSV files.
2. Separating ECG signal features from their corresponding class labels.
3. Converting the data into numerical arrays.
4. Reshaping ECG signals into a one-dimensional sequence with one channel.
5. Preparing labels for five-class classification.
6. Passing the processed signals to the respective deep learning models.

The input shape for each model is:

`(187, 1)`

The output layer generates predictions for five heartbeat categories.

**Preprocessing note:** The exact filtering, normalization, segmentation, and patient-level partitioning procedures depend on the CSV preparation pipeline. These should be documented from the actual preprocessing code rather than assumed from the original database.

---

## Deep Learning Algorithms

This project implements and evaluates six deep learning architectures.

### 1. One-Dimensional Convolutional Neural Network (1D CNN)

**Implementation:** `CNN/ecg-cnn.ipynb`

A one-dimensional CNN automatically extracts local waveform features from ECG sequences.

Convolutional layers learn patterns associated with ECG signal morphology, including QRS complexes and other local waveform characteristics.

**Architecture components:**
- One-dimensional convolutional layers.
- Activation functions.
- Pooling layers.
- Flattening or feature aggregation.
- Fully connected layers.
- Softmax classification output.

**Research objective:** Establish a baseline deep learning architecture for ECG heartbeat classification.

### 2. CNN–LSTM

**Implementation:** `CNN+BiLSTM/cnn-bilstm-ecg (1).ipynb`

CNN–LSTM combines convolutional feature extraction with recurrent temporal learning.

The CNN component extracts local ECG features, while the LSTM component learns sequential dependencies from the extracted representations.

**Architecture components:**
- CNN feature extraction.
- LSTM sequence learning.
- Dense classification layers.
- Softmax output.

**Research objective:** Investigate whether combining local feature extraction and temporal learning improves ECG classification.

**Architecture clarification:** The saved model architecture in this repository contains a unidirectional LSTM layer. Therefore, this implementation is described as CNN–LSTM rather than CNN–BiLSTM, despite the folder name.

### 3. Bidirectional Long Short-Term Memory (BiLSTM)

**Implementation:** `BiLSTM/bilstm-ecg (1).ipynb`

BiLSTM processes sequential information in both forward and backward directions.

This enables the architecture to learn contextual relationships from both directions of the ECG sequence.

**Architecture components:**
- Forward LSTM.
- Backward LSTM.
- Bidirectional sequence processing.
- Dense classification layers.
- Softmax output.

**Research objective:** Evaluate bidirectional temporal learning for ECG heartbeat classification.

### 4. Gated Recurrent Unit (GRU)

**Implementation folder:** `GRU/`

GRU is a recurrent neural network architecture designed to learn sequential dependencies efficiently.

It uses update and reset gates to control the information passed through the network.

**Architecture components:**
- Update gate.
- Reset gate.
- Recurrent sequence processing.
- Classification layers.
- Five-class output.

**Research objective:** Evaluate a computationally efficient recurrent architecture for ECG sequence classification.

### 5. Residual Network 1D (ResNet1D)

**Implementation:** `RESNER1D/resnet1d-ecg (1).ipynb`

ResNet1D applies residual learning to one-dimensional ECG signals.

Residual connections allow information to pass through shortcut pathways, helping deeper networks learn more effectively.

**Architecture components:**
- One-dimensional convolutional layers.
- Residual blocks.
- Shortcut connections.
- Deep feature extraction.
- Classification layers.

**Research objective:** Investigate the effectiveness of residual learning for extracting ECG features and classifying heartbeat categories.

### 6. Transformer

**Implementation folder:** `TRANSFORMER/`

The Transformer architecture uses self-attention mechanisms to learn relationships between different positions in an ECG sequence.

Unlike traditional recurrent architectures, self-attention can model relationships across the sequence without sequential recurrent processing.

**Architecture components:**
- Input representation.
- Positional information.
- Multi-head self-attention.
- Feed-forward network.
- Classification layers.

**Research objective:** Investigate attention-based sequence modelling for ECG heartbeat classification.

---

## Experimental Results

The following results represent the recorded experimental performance of the six deep learning architectures in this repository.

### Training and Testing Accuracy

| Algorithm | Training Accuracy | Testing Accuracy |
|---|---:|---:|
| 1D CNN | 92.38% | 94.49% |
| CNN–LSTM | 99.23% | 98.06% |
| BiLSTM | 93.36% | 92.02% |
| GRU | 91.17% | 91.27% |
| ResNet1D | 99.55% | 98.37% |
| Transformer | 95.85% | 95.13% |

*Training accuracy represents the final-epoch values reported in the experiment logs. Testing accuracy is taken from the saved evaluation metrics.*

### Testing Classification Metrics

| Algorithm | Accuracy | Macro Precision | Macro Recall | Macro F1-score |
|---|---:|---:|---:|---:|
| 1D CNN | 94.49% | 77.42% | 88.43% | 81.01% |
| CNN–LSTM | 98.06% | 88.83% | 91.83% | 90.25% |
| BiLSTM | 92.02% | 67.87% | 91.24% | 74.30% |
| GRU | 91.27% | 67.47% | 92.46% | 74.45% |
| ResNet1D | 98.37% | 92.29% | 90.86% | 91.48% |
| Transformer | 95.13% | 74.62% | 93.10% | 80.65% |

### ROC-AUC and Training Time

| Algorithm | Macro ROC-AUC | Training Time |
|---|---:|---:|
| 1D CNN | 0.9831 | 105.40 seconds |
| CNN–LSTM | 0.9921 | 302.19 seconds |
| BiLSTM | 0.9851 | 844.68 seconds |
| GRU | 0.9871 | 459.06 seconds |
| ResNet1D | 0.9944 | 334.54 seconds |
| Transformer | 0.9912 | 337.10 seconds |

### Experimental Analysis

- **ResNet1D** achieved the highest testing accuracy of 98.37%.
- **ResNet1D** also achieved the highest macro F1-score of 91.48%.
- **CNN–LSTM** achieved a testing accuracy of 98.06% and a macro F1-score of 90.25%.
- **Transformer** achieved the highest macro recall of 93.10%.
- **GRU** and **BiLSTM** demonstrated high macro recall, but their macro precision and F1-scores were comparatively lower.
- **1D CNN** provides a baseline for comparing more complex deep learning architectures.

These results are based on the current saved experimental runs. They should not be interpreted as evidence of clinical diagnostic performance.

---

## Evaluation Metrics

The following evaluation metrics are used to assess the classification performance of the models.

### Accuracy

Measures the proportion of correctly classified samples.

\[
Accuracy = \frac{TP+TN}{TP+TN+FP+FN}
\]

### Precision

Measures how many samples predicted as positive are actually positive.

\[
Precision = \frac{TP}{TP+FP}
\]

### Recall

Measures how many actual positive samples are correctly identified.

\[
Recall = \frac{TP}{TP+FN}
\]

### F1-score

Represents the harmonic mean of precision and recall.

\[
F1 = 2 \times \frac{Precision \times Recall}{Precision+Recall}
\]

### ROC-AUC

Receiver Operating Characteristic – Area Under the Curve measures the model's ability to distinguish between classes.

Macro-averaged metrics give equal importance to each class and are particularly useful for evaluating imbalanced classification datasets.

---

## Results and Visualizations

The repository contains saved experimental outputs for the six algorithms.

The available result artifacts include:

- Training accuracy plots.
- Validation accuracy plots.
- Training loss plots.
- Validation loss plots.
- Confusion matrices.
- Normalized confusion matrices.
- ROC-AUC curves.
- Classification reports.
- Saved evaluation metrics.
- Model checkpoints.

### Result Directories

```text
CNN/
└── results/
    └── ecg_results/
        └── 01_cnn/

CNN+BiLSTM/
└── results/
    └── ecg_results/
        └── 02_cnn_lstm/

BiLSTM/
└── results/
    └── ecg_results/
        └── 03_bilstm/

GRU/
└── results (1)/
    └── ecg_results/
        └── 04_gru/

RESNER1D/
└── results (2)/
    └── ecg_results/
        └── 05_resnet1d/

TRANSFORMER/
└── results (3)/
    └── ecg_results/
        └── 06_transformer/
```

---

## Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Programming language |
| TensorFlow | Deep learning framework |
| Keras | Neural network implementation |
| NumPy | Numerical computation |
| Pandas | Dataset processing |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Model evaluation |
| Jupyter Notebook | Experiment development |
| Kaggle | GPU-enabled experimentation |
| Git | Version control |
| GitHub | Project hosting |

---

## Repository Structure

```text
Cardiac-Arrhythmia-Detection-Using-Deep-Learning/
│
├── CNN/
│   ├── ecg-cnn.ipynb
│   ├── CNN_OUTPUT.txt
│   └── results/
│       └── ecg_results/
│           └── 01_cnn/
│
├── CNN+BiLSTM/
│   ├── cnn-bilstm-ecg (1).ipynb
│   ├── CNN+BiLSTM OUTPUT.txt
│   └── results/
│       └── ecg_results/
│           └── 02_cnn_lstm/
│
├── BiLSTM/
│   ├── bilstm-ecg (1).ipynb
│   ├── BiLSTIM OUTPUT.txt
│   └── results/
│       └── ecg_results/
│           └── 03_bilstm/
│
├── GRU/
│   ├── GRU OUTPUT.txt
│   └── results (1)/
│       └── ecg_results/
│           └── 04_gru/
│
├── RESNER1D/
│   ├── resnet1d-ecg (1).ipynb
│   ├── RESNET1D OUTPUT.txt
│   └── results (2)/
│       └── ecg_results/
│           └── 05_resnet1d/
│
├── TRANSFORMER/
│   ├── TRANSFORMER OUTPUT.txt
│   └── results (3)/
│       └── ecg_results/
│           └── 06_transformer/
│
└── README.md
```

**Repository note:** The inspected repository tree contains training notebooks for CNN, CNN–LSTM, BiLSTM, and ResNet1D. GRU and Transformer output and result folders are present, but their training source notebooks or Python scripts were not found in the inspected tree.

---

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Pavanateja2007-aiml/Cardiac-Arrhythmia-Detection-Using-Deep-Learning.git
```

### 2. Navigate to the project directory

```bash
cd Cardiac-Arrhythmia-Detection-Using-Deep-Learning
```

### 3. Create a Python virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install the required libraries

```bash
pip install tensorflow numpy pandas matplotlib seaborn scikit-learn jupyter
```

### 6. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the required algorithm notebook and configure the dataset paths before executing the experiment.

---

## Dataset Configuration

The dataset CSV files are not included in this repository.

Prepare or obtain the preprocessed MIT-BIH-derived heartbeat dataset and place the following files in your dataset directory:

```text
dataset/
│
├── mitbih_train.csv
└── mitbih_test.csv
```

The notebooks expect the corresponding 187-value ECG sequence representation and five-class labels.

**Important:** The original PhysioNet database contains raw ECG recordings and annotations. It is not directly interchangeable with the preprocessed CSV files. Ensure the preprocessing and class-label mapping are compatible with the notebooks.

---

## Research Limitations

This project is an experimental deep learning study. The following limitations should be considered:

1. **Class imbalance:** The Normal class represents most of the test samples.
2. **Patient-level separation:** The independence of training and testing subjects must be verified to prevent patient-level data leakage.
3. **External validation:** Evaluation on independent ECG datasets is needed to assess generalization.
4. **Architecture verification:** The saved CNN–LSTM architecture uses a unidirectional LSTM rather than a bidirectional LSTM.
5. **Reproducibility:** Complete source code, preprocessing procedures, dependency versions, and random seeds should be maintained for all six experiments.
6. **Clinical validation:** The current experiments do not establish clinical diagnostic reliability.

## Future Improvements

- Add complete GRU and Transformer training source code.
- Verify patient-independent training and testing splits.
- Implement and evaluate a true CNN–BiLSTM architecture.
- Investigate class-weighted learning and other imbalance-handling techniques.
- Perform systematic hyperparameter optimization.
- Evaluate class-wise sensitivity and specificity.
- Conduct external validation using independent ECG datasets.
- Explore explainability methods such as Grad-CAM and attention visualization.
- Investigate lightweight architectures for real-time ECG classification.
- Improve reproducibility through documented configurations and fixed random seeds.

---

## Conclusion

This project investigates six deep learning architectures for automated cardiac arrhythmia classification using preprocessed ECG heartbeat signals derived from the MIT-BIH Arrhythmia Database.

The dataset used in the experiments contains 109,445 heartbeat samples, including 87,554 training samples and 21,891 testing samples. Each sample contains 187 ECG signal values and belongs to one of five heartbeat categories.

The experimental comparison shows that ResNet1D achieved the highest recorded testing accuracy of 98.37%, followed by CNN–LSTM at 98.06%.

The study also compares macro precision, macro recall, macro F1-score, ROC-AUC, and training time to provide a broader evaluation of the six architectures.

Further work involving patient-independent evaluation, external validation, reproducibility, and clinical assessment is necessary before considering these approaches for real-world medical applications.

---

## References

1. Moody, G. B., and Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine*, 20(3), 45–50.
2. MIT-BIH Arrhythmia Database, PhysioNet: https://physionet.org/content/mitdb/1.0.0/
3. Hochreiter, S., and Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*.
4. Cho, K. et al. (2014). Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation.
5. He, K. et al. (2016). Deep Residual Learning for Image Recognition.
6. Vaswani, A. et al. (2017). Attention Is All You Need.

---

## Author

**Vemuri Venkata Satya Markandeya Pavanateja**

AI/ML Engineer | Research-Driven Builder

- **GitHub:** https://github.com/Pavanateja2007-aiml
- **LinkedIn:** https://www.linkedin.com/in/vvsmpt-aiml/

**Repository:** https://github.com/Pavanateja2007-aiml/Cardiac-Arrhythmia-Detection-Using-Deep-Learning

---

## Disclaimer

This project is intended exclusively for educational and research purposes. The experimental models are not approved medical devices and must not be used as substitutes for professional medical diagnosis, clinical interpretation, or treatment decisions.
