# OpenADMET Blind Challenge: Predicting PXR Induction

This repository documents the end-to-end methodology and development workflow utilized for the **OpenADMET Blind Challenge: PXR Induction Prediction** (Task 1: Activity Prediction, targeting $\text{pEC}_{50}$).

Our solution features a highly robust, reproducible, and hybrid pipeline that seamlessly bridges **visual programming (KNIME Analytics Platform)** and **programmatic deep learning/automated machine learning (Python)**.

---

## 🚀 Hybrid Pipeline Architecture Overview

The target dataset contains 513 unique compounds. To maximize predictive performance and generalizability, we developed an interleaved visual-programmatic data flow:

```
[Raw Data] 
   │
   ▼ (KNIME: Phase 1 Setup Workflow)
1. Standardization, Scaffold Clustering & Out-of-Distribution Splitting
   │
   ▼ (KNIME: Phase 2 Setup Workflow)
2. Phase 2 Dynamic Dataset Expansion
   │
   ▼ (KNIME: ChemProp v2 Formatting Workflow) [Hub Link ①]
3. CSV preparation for D-MPNN representation
   │
   ▼ (Python / PyTorch Environment)
4. CheMeleon-Initialized D-MPNN FFN Embedding Extraction (Deep Feature Generation)
   │
   ▼ (KNIME: Feature Integration Workflow) [Hub Link ③]
5. Merging Raw Molecular Descriptors with D-MPNN Embeddings
   │
   ▼ (Python / PyCaret Environment)
6. PyCaret Automated ML (LightGBM Training, Hyperparameter Optimization & Blending)
   │
   ▼ (KNIME: Submission Formatting Workflow) [Hub Link ⑤]
7. Back-transformation, threshold sanity checks & CSV formatting
   │
   ▼
[Submission Ready File]
```

---

## 📦 1. Data Ingestion & Preprocessing (KNIME)

The initial preprocessing, curation, and exploratory pipeline were completed within the **KNIME Analytics Platform** (v5.x). 
The production KNIME workflow is publicly available via the KNIME Community Hub: [KNIME Workflow Hub - Phase 1 Setup](https://hub.knime.com/a/F-k1X1V7u6AfuvwR).

### Source Datasets
All competition datasets were obtained from the official Hugging Face repository: [OpenADMET PXR Challenge Dataset](https://huggingface.co/datasets/openadmet/pxr-challenge-train-test/tree/main).
- For Stage 1, `pxr-challenge_TRAIN.csv` was selected as the baseline training split.

### Preprocessing & EDA Workflow Overview
The dataset was systematically curated through a modular five-stage KNIME pipeline to ensure chemical integrity:
1. **Analytical Data Loading & Standardization**: Raw structures and metadata are imported, standardized, and vetted for formatting inconsistencies.
2. **Scaffold-Based Clustering**: Molecular structures are clustered using Bemis-Murcko scaffolds to identify structurally related compounds and capture chemical diversity patterns.
3. **Selective Curation & Filtering**:
   - Detects and removes outlier records violating expected chemical domains.
   - Generates molecular fingerprints (ECFP4) and multi-dimensional RDKit descriptors for downstream machine learning models.
4. **Chemical Space Dimensionality Reduction**: PCA (Principal Component Analysis) is applied to project high-dimensional descriptors onto a 2D scatter plot, verifying that the curated training distribution matches the target test distribution.
5. **Reproducible Archiving**: Preprocessed arrays are exported directly as standardized CSVs ready for modeling.

### Critical Methodology: Scaffold-based Validation and Outlier Detection
- **Out-of-Distribution Validation**: A comparative analysis was performed between `pxr-challenge_TEST_BLINDED.csv` and the training split using **Bemis-Murcko skeletal frameworks**. To prevent data leakage and evaluate generalizability on unseen chemistry, half of the training compounds sharing identical scaffolds with the blinded test compounds were partitioned out and designated as an external validation set.
- **Anomalous Outlier Treatment**: Based on critical distributions across four selected structural descriptors, identified statistical molecular outliers were systematically pruned from the baseline training distribution to stabilize regression models. Detailed filtering criteria are documented within the KNIME node annotations.

---

## 📈 2. Phase 2 Dynamic Dataset Expansion (KNIME)

For the subsequent challenge phase, the training set was dynamically augmented to exploit newly unblinded target metrics. The expanded pipeline is hosted at: [KNIME Workflow Hub - Phase 2 Expansion](https://hub.knime.com/a/T1SYbYoe5K9TxKK-).

Upon the release of phase-specific actual assays on **May 27, 2026**, the newly unblinded datasets:
- `pxr-challenge_TEST_PHASE_1_UNBLINDED.csv`
- `pxr-challenge_htchem-libraries_TRAIN.csv`

were processed, and all compounds possessing valid validated $\text{EC}_{50}$ experimental target values were incorporated directly into the augmented baseline training set to enrich training diversity for Phase 2 modeling.

---

## 🧪 3. Advanced Feature Engineering & Modeling

Our core machine learning modeling utilizes a hybrid deep feature extraction and Auto-ML optimization strategy.

### Step ①: ChemProp v2 Target Formatting (KNIME)
* **KNIME Workflow Hub**: [Data Preparation for Chemprop2](https://hub.knime.com/a/T1SYbYoe5K9TxKK-)
* **Method**: Prepared high-density tables matching ChemProp v2 formatting standards (standardizing SMILES representations, removing redundant metadata, and aligning regression targets).

### Step ②: CheMeleon-Initialized D-MPNN Feature Extraction & Model Training (Python)
* **Method**: Using a dedicated PyTorch-enabled virtual environment, we loaded **CheMeleon**, a foundation molecular representation model. We utilized ChemProp v2 to load pre-trained weights, perform hyperparameter optimization, train our model, and extract the **Feed-Forward Network (FFN) Embeddings** from the latent layer. This represents each molecule as a rich information-dense deep vector capturing subtle local-and-global chemical topologies.
* **Scripts**:
  - `scripts/chemeleon_model_training.py`: Integrates 5-fold cross-validation for hyperparameter tuning, model training, and predictions on Phase 2 unblinded datasets.
  - `scripts/chemeleon_feature_extraction.py`: Performs chunked embedding extraction on SMILES with custom molecule padding and error-handling.

> [!IMPORTANT]
> **【重要 / Important Notice】** 
> 本リポジトリで公開しているPythonスクリプト（モデル生成および特徴量抽出）は、モデル生成手法の概要を伝えるための**サンプルコード**です。ディレクトリパスやファイル名などは、実際にご自身のローカル実行環境やフォルダ構成に合わせて適宜カスタマイズして実行していただく必要があります。
> 
> *The Python scripts provided in this repository (for model generation and feature extraction) are illustrative **sample implementations** designed to demonstrate the conceptual modeling workflow. You must customize the directory paths, filenames, and environment settings to align with your local computing environment and folder structures before execution.*

### Step ③: Multi-Modal Feature Integration (KNIME)
* **KNIME Workflow Hub**: [Feature Merging & Table Integration](https://hub.knime.com/a/UxQ1d20UmkO-HoA_)
* **Method**: Merged traditional RDKit physicochemical descriptors, structural ECFP fingerprints, and the newly generated deep **CheMeleon FFN Embeddings** using precise joint nodes. This multi-modal feature set combines direct chemical properties with advanced latent representations.

### Step ④: PyCaret Automated Machine Learning (Python)
* **Method**: Created a specialized PyCaret-focused conda virtual environment to run an Automated Machine Learning (AutoML) pipeline.
  1. **Setup**: Structured the experiment with target normalization, outlier removal, multicollinearity prevention, and 5-fold cross-validation.
  2. **Model Screening**: Evaluated multiple estimators (Random Forest, XGBoost, CatBoost, ExtraTrees, LightGBM).
  3. **Optimization**: **LightGBM** was selected as the champion model. We performed hyperparameter tuning via Optuna/Randomized Search nodes.
  4. **Ensembling**: Applied final model blending to stabilize Out-of-Distribution (OOD) predictions.
* **Scripts**:
  - `scripts/pycaret_lgb_modeling.py`: Runs the Automated Machine Learning (AutoML) pipeline, executes external 5-fold cross-validation, tunes hyperparameters for LightGBM, and saves finalized model weights.

> [!IMPORTANT]
> **【重要 / Important Notice】** 
> 本リポジトリで公開しているPythonスクリプト（モデル生成、特徴量抽出、およびPyCaretモデリング）は、モデル生成・最適化手法の概要を伝えるための**サンプルコード**です。ディレクトリパスやファイル名などは、実際にご自身のローカル実行環境やフォルダ構成に合わせて適宜カスタマイズして実行していただく必要があります。
> 
> *The Python scripts provided in this repository (for model generation, feature extraction, and PyCaret modeling) are illustrative **sample implementations** designed to demonstrate the conceptual modeling and optimization workflow. You must customize the directory paths, filenames, and environment settings to align with your local computing environment and folder structures before execution.*

### Step ⑤: Post-Processing & Submission Formatting (KNIME)
* **KNIME Workflow Hub**: [Final Prediction Formatting](https://hub.knime.com/a/UxQ1d20UmkO-HoA_)
* **Method**: Re-imported final prediction arrays into KNIME. Applied inverse transformation algorithms to align predictions with Hugging Face submission specifications. Performed automated sanity checks to flag and cap non-physical out-of-range values.

---

## 🛠️ Repository Directory & Setup

We are organizing this repository to separate the visual workflows from the Python execution scripts:

```
├── README.md               <-- You are here
├── .gitignore              <-- Tailored for KNIME temporary files and Python virtual environments
├── workflows/              <-- Exported KNIME workflow files (.knwf) (Planned)
└── scripts/                <-- Python source code
    ├── requirements_chemprop.txt
    ├── requirements_pycaret.txt
    ├── chemeleon_model_training.py       <-- Phase 2 integration & model training script
    ├── chemeleon_feature_extraction.py   <-- Chunk-based FFN embedding extraction script
    └── pycaret_lgb_modeling.py           <-- AutoML-based LightGBM tuning & modeling script
```

---

## 👥 Contributors & Acknowledgements

* **KNIME Hub Community**: For workflow building blocks and node frameworks.
* **OpenADMET Organizers**: For providing the raw PXR datasets and benchmarking platform.
* Developed with ❤️ by **Zassou-Syk** (KNIMEST Team).

2026_0810_Test