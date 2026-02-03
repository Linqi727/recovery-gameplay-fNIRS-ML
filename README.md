# recovery-gameplay-fNIRS-ML
machine learning pipeline designed to predict recovery experience from fNIRS data.

# Key Features
1. fNIRS Preprocessing:
Signal conversion (Raw -> Optical Density -> Haemoglobin).
Motion Artifact Correction: Temporal Derivative Distribution Repair (TDDR).
Systemic Noise Removal: Short-channel regression (if channels available).

2. Feature Extraction:
Extracts a rich set of features (~100+) per channel/hemoglobin type.
Categories: Temporal statistics, Stability variants (rolling std), Non-linear dynamics (Sample Entropy, Permutation Entropy, Hurst Exponent), and Signal Coupling (HbO-HbR correlation).

3. Validation Strategy:
Nested Cross-Validation: Subject-independent Outer Fold (GroupKFold) + Inner Fold for Hyperparameter Tuning.
Permutation Testing: Calculates empirical p-values (1000 permutations) to ensure statistical significance.

4. Multi-Model Comparison:
Evaluates 7 classifiers simultaneously: Logistic Regression, SVM (Linear & RBF), Random Forest, Gradient Boosting, LDA, and KNN.

5. Visualization:
Generates ROC Curves, Confusion Matrices, and Performance Heatmaps.

# Requirements
The project relies on the following Python packages:

pip install numpy pandas matplotlib seaborn scipy scikit-learn mne mne-nirs

# Project Structure
.
├── machine_learning.py      # The main script
├── stus.csv                 # Metadata/Labels file (Must contain 'id', 'phase_num', 'req_control')
├── fnirs/
│   └── raw/
│       ├── subject01.snirf  # Raw fNIRS data in SNIRF format
│       ├── subject02.snirf
│       └── ...
└── derivatives_nested_cv/   # (Auto-generated) Output directory
    ├── extracted_features.csv
    ├── nested_cv_results.csv
    └── figs/                # Generated plots


# License

MIT
