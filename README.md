# OpenADMET Blind Challenge: Predicting PXR Induction

This repository documents the methodology and development workflow utilized for the **OpenADMET Blind Challenge: PXR Induction Prediction**. 
Specifically, it records the dataset preparation and exploratory data analysis (EDA) for **Task 1: Activity Prediction**, which aims to predict $\text{pEC}_{50}$ values for a blind test set containing 513 unique compounds across two distinct evaluation phases.

## 1. Data Ingestion & Preprocessing Pipeline

The entire preprocessing, curation, and exploratory pipeline was completed within the **KNIME Analytics Platform** (v5.x). 
The production KNIME workflow is publicly available via the KNIME Community Hub: [KNIME Workflow Hub - Phase 1 Setup](https://hub.knime.com/a/F-k1X1V7u6AfuvwR).

### Source Datasets
All competition datasets were obtained from the official Hugging Face repository: [OpenADMET PXR Challenge Dataset](https://huggingface.co/datasets/openadmet/pxr-challenge-train-test/tree/main). 
- For Stage 1, [pxr-challenge_TRAIN.csv](https://huggingface.co/datasets/openadmet/pxr-challenge-train-test/blob/main/pxr-challenge_TRAIN.csv) was selected as the baseline training split.

### Preprocessing & EDA Workflow Overview
The dataset was systematically curated through a modular five-stage KNIME pipeline to ensure chemical integrity and optimal data density:

1. **Analytical Data Loading & Standardization**: Raw structures and metadata are imported, standardized, and vetted for formatting inconsistencies.
2. **Scaffold-Based Clustering**: Molecular structures are clustered using Bemis-Murcko scaffolds to identify structurally related compounds and capture chemical diversity patterns.
3. **Selective Curation & Filtering**:
   - Compiles final splits for training, validation, and testing.
   - Detects and removes outlier records violating expected chemical domains.
   - Generates molecular fingerprints (ECFP4) and multi-dimensional RDKit descriptors for downstream machine learning models.
4. **Chemical Space Dimensionality Reduction**: PCA (Principal Component Analysis) is applied to project high-dimensional descriptors onto a 2D scatter plot, verifying that the curated training distribution matches the target test distribution.
5. **Reproducible Archiving**: Preprocessed arrays are exported directly as standardized CSVs ready for modeling.

### Critical Methodology: Scaffold-based Validation and Outlier Detection
- **Out-of-Distribution Validation**: A comparative analysis was performed between [pxr-challenge_TEST_BLINDED.csv](https://huggingface.co/datasets/openadmet/pxr-challenge-train-test/blob/main/pxr-challenge_TEST_BLINDED.csv) and the training split using **Bemis-Murcko skeletal frameworks**. To prevent data leakage and evaluate generalizability on unseen chemistry, half of the training compounds sharing identical scaffolds with the blinded test compounds were partitioned out and designated as an external validation set.
- **Anomalous Outlier Treatment**: Based on critical distributions across four selected structural descriptors, identified statistical molecular outliers were systematically pruned from the baseline training distribution to stabilize regression models. Detailed filtering criteria are documented within the KNIME node annotations.

---

## 2. Phase 2 Dynamic Dataset Expansion

For the subsequent challenge phase, the training set was dynamically augmented to exploit newly unblinded target metrics. The expanded pipeline is hosted at: [KNIME Workflow Hub - Phase 2 Expansion](https://hub.knime.com/a/T1SYbYoe5K9TxKK-).

Upon the release of phase-specific actual assays on **May 27, 2026**, the newly unblinded datasets:
- [pxr-challenge_TEST_PHASE_1_UNBLINDED.csv](https://huggingface.co/datasets/openadmet/pxr-challenge-train-test/blob/main/pxr-challenge_TEST_PHASE_1_UNBLINDED.csv)
- [pxr-challenge_htchem-libraries_TRAIN.csv](https://huggingface.co/datasets/openadmet/pxr-challenge-train-test/blob/main/pxr-challenge_htchem-libraries_TRAIN.csv)

were processed, and all compounds possessing valid validated $\text{EC}_{50}$ experimental target values were incorporated directly into the augmented baseline training set to enrich training diversity for Phase 2 modeling.
