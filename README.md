# DiffFlaky: DiffFlaky: Diffusion-Enhanced Framework for Flaky Test Prediction on Imbalanced Data
DiffFlaky is a feature-level augmentation framework based on conditional diffusion models. Unlike traditional methods (SMOTE, GAN) that rely on linear interpolation or suffer from mode collapse, DiffFlaky learns the underlying distribution of flaky test features and generates diverse, high-quality synthetic samples directly in the feature space.

## Project Overview
This project is the code implementation corresponding to the paper "DiffFlaky: DiffFlaky: Diffusion-Enhanced Framework for Flaky Test Prediction on Imbalanced Data". DiffFlaky is a feature-level augmentation framework that leverages conditional denoising diffusion probabilistic models (DDPM) to generate high-quality synthetic flaky samples directly in the feature representation space. It operates on either expert-designed metrics (16-dim) or CodeBERT-based semantic embeddings (768-dim), and seamlessly integrates with existing flaky test predictors as a plug-in module.

## Key Features
Feature-level Augmentation – Generates synthetic samples directly in the representation space, avoiding the complexity of raw code generation
Plug-and-Play Design – Integrates with FlakeFlagger, Flakify, and DeepFlaky without modifying their core architectures
Boundary-Aware Generation – Focuses on informative samples near the decision boundary for both minority and majority classes
Conditional Diffusion Model – Uses a U-Net architecture with class conditioning for controlled generation

## Environment Requirements
The dependencies required to run the project can be installed using the `requirements.txt` file. Use the following command:

```bash
pip install -r requirements.txt
```

## Usage
To run the project, you can follow these steps:
1. Clone the repository:
2. Ensure you have the necessary configurations set in `DiffFlaky-RQ1-deepflaky-with-diffusion.py`, `DiffFlaky-RQ1-flakeflagger-with-diffusion.py`, `DiffFlaky-RQ1-flakify-with-diffusion.py` , `DiffFlaky-RQ2-deepflaky-with-GAN.py` , `DiffFlaky-RQ2-flakeflagger-with-SMOTE.py` , `DiffFlaky-RQ2-flakify-with-VAE.py`, etc. You may need to adjust paths or parameters according to your environment and dataset.
3. Execute the script:
   ```bash
   python `DiffFlaky-RQ1-deepflaky-with-diffusion.py`
   python `DiffFlaky-RQ1-flakeflagger-with-diffusion.py`
   python `DiffFlaky-RQ1-flakify-with-diffusion.py`
   python `DiffFlaky-RQ2-deepflaky-with-GAN.py`
   python `DiffFlaky-RQ2-flakeflagger-with-SMOTE.py`
   python `DiffFlaky-RQ2-flakify-with-VAE.py`
   ...
   ```
4. The results will be saved in the `FlakeFlagger_results`, `Flakify_results` and `DeepFlaky_results`directory.

## Project Structure
```
DiffFlaky/
│
├── codebert-base/                 # CodeBERT model files (LFS)
├── dataset_for_flakeflagger/      # FlakeFlagger dataset
│   ├── Information_gain_per_feature.csv
│   ├── processed_data_with_vocabulary_per_test.csv
│   └── processed_data.csv
├── dataset_for_flakify/           # Flakify dataset
│   ├── filtered_Flakify_FlakeFlagger_dataset_with_semantic.csv
│   ├── test_cases_with_empty_code.csv
│   └── test_cases_with_missing_code.csv
├── dataset_for_Deepflaky/         # DeepFlaky dataset
│   ├── Information_gain_per_feature.csv
│   ├── processed_data_with_vocabulary_per_test.csv
│   └── processed_data.csv
├── original_tests/                # Original test cases
├── input_data/
│   ├── FlakeFlaggerFeature.csv
│   └── FlakeFlaggerFeaturesTypes.csv
│
├── FlakeFlagger_results/          # FlakeFlagger experiment results
├── Flakify_results/               # Flakify experiment results
├── Deepflaky_results/             # DeepFlaky experiment results
│
├── DiffFlaky-RQ1-*.py             # RQ1: Comparison with original methods
├── DiffFlaky-RQ2-*.py             # RQ2: Comparison with augmentation methods
│
├── requirements.txt               # Python dependencies
└── README.md
```
