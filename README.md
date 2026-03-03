# Fake News Detection Project

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white" alt="Jupyter Notebook">
  <img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white" alt="Scikit-Learn">
  <img src="https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white" alt="TensorFlow/Keras">
  <img src="https://img.shields.io/badge/PyTorch-Transformers-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/HuggingFace-Transformers-FFD21E" alt="Transformers">
</p>

## Table of Contents

- [Fake News Detection Project](#fake-news-detection-project)
- [Table of Contents](#table-of-contents)
- [1. Project Overview](#1-project-overview)
- [2. Dataset and Artifact Policy](#2-dataset-and-artifact-policy)
- [3. Repository Structure](#3-repository-structure)
- [4. How to Reproduce the Analysis](#4-how-to-reproduce-the-analysis)
  - [4.1. Clone the repository](#41-clone-the-repository)
  - [4.2. Create and activate virtual environment](#42-create-and-activate-virtual-environment)
  - [4.3. Install dependencies](#43-install-dependencies)
  - [4.4. Prepare local data](#44-prepare-local-data)
  - [4.5. Run notebooks (recommended order)](#45-run-notebooks-recommended-order)
  - [4.6. Run final test inference](#46-run-final-test-inference)
- [5. Analysis Outline](#5-analysis-outline)
- [6. Class Mapping](#6-class-mapping)
- [7. Reports](#7-reports)
- [8. Technology Stack](#8-technology-stack)
- [9. Authors](#9-authors)
- [10. License](#10-license)

End-to-end fake news classification workflow using classical ML, deep learning, and transformer-based stacking ensembles.

This project was developed as part of the Ironhack Data Science & Machine Learning Bootcamp.

---

## 1. Project Overview

This project compares multiple text-classification approaches for fake news detection with a notebook-first, reproducible workflow.

Main goals:

- Build baseline linear models with TF-IDF.
- Train CNN and hybrid neural architectures.
- Train transformer-based models with engineered auxiliary features.
- Combine base learners using stacking meta-models.
- Keep experiment tracking and model artifacts organized for reproducible inference.

---

## 2. Dataset and Artifact Policy

Main local dataset files used by notebooks:

- `data/original/training_data.csv`
- `data/original/testing_data.csv`
- `data/splits/train.csv`
- `data/splits/val.csv`

Repository policy:

- Data files and trained model artifacts are kept locally in `data/` and `models/`.
- Final shareable outputs should go to `reports/`.
- Figures and plots should go to `images/`.

---

## 3. Repository Structure

```text
fake_news/
├── data/
│   ├── original/
│   │   ├── training_data.csv
│   │   └── testing_data.csv
│   ├── preprocessed/
│   └── splits/
├── images/
├── models/
│   ├── *.joblib
│   ├── *.keras
│   ├── *.pth
│   └── roberta_base_tokenizer/
├── notebooks/
│   ├── preprocess.ipynb
│   ├── 01_logistic_regression_linear_svm_models.ipynb
│   ├── 02_cnn.ipynb
│   ├── 03_roberta_transformer.ipynb
│   ├── 04_deberta_transformer.ipynb
│   ├── 05_distilbert_transformer.ipynb
│   ├── 06_stacking_ensemble.ipynb
│   ├── 07_stacking_transformers.ipynb
│   └── EDA_fake_news.ipynb
├── reports/
│   ├── Fake News Detection.html
│   └── model_performance_report.csv
├── utils/
│   ├── __init__.py
│   └── utils_reporting.py
├── predict_testing_roberta.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 4. How to Reproduce the Analysis

### 4.1. Clone the repository

```bash
git clone [<repo-url>](https://github.com/alexandrade1978/fake-news-transformer-stacking)
cd fake_news
```

### 4.2. Create and activate virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4.3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4.4. Prepare local data

Ensure these files exist locally before running notebooks:

```text
data/original/training_data.csv
data/original/testing_data.csv
```

### 4.5. Run notebooks (recommended order)

```text
1. notebooks/preprocess.ipynb
2. notebooks/01_logistic_regression_linear_svm_models.ipynb
3. notebooks/02_cnn.ipynb
4. notebooks/03_roberta_transformer.ipynb
5. notebooks/04_deberta_transformer.ipynb
6. notebooks/05_distilbert_transformer.ipynb
7. notebooks/06_stacking_ensemble.ipynb
8. notebooks/07_stacking_transformers.ipynb
```

### 4.6. Run final test inference

Use the saved RoBERTa + extra features artifacts to overwrite labels in `data/original/testing_data.csv`:

```bash
python predict_testing_roberta.py
```

---

## 5. Analysis Outline

The notebook pipeline covers:

1. **Data exploration and preprocessing**
	- Initial EDA and class distribution checks.
	- Data cleaning and train/validation split setup.

2. **Classical baselines**
	- Logistic Regression and Linear SVM with TF-IDF features.

3. **Deep learning models**
	- CNN and hybrid CNN/LSTM approaches with engineered features.

4. **Transformer models with extra features**
	- RoBERTa, DeBERTa, and DistilBERT fine-tuning.

5. **Stacking ensembles**
	- Ensemble over neural baselines and transformer models via meta-classifiers.

6. **Reporting and export**
	- Performance tracking in `reports/model_performance_report.csv`.
	- Final report artifacts in `reports/`.

---

## 6. Class Mapping

- `0` = **Real News**
- `1` = **Fake News**

---

## 7. Reports

- Main metric log: `reports/model_performance_report.csv`
- Main report artifact: `reports/Fake News Detection.html`

---

## 8. Technology Stack

- Python 3.x
- Jupyter Notebook
- pandas, NumPy
- scikit-learn
- TensorFlow / Keras
- PyTorch
- Hugging Face Transformers
- matplotlib, seaborn

---

## 9. Authors

- Alexandre Andrade
- Manish 

---

## 10. License

This project is licensed under the MIT License.
See [LICENSE](LICENSE) for full details.
