# Machine Learning Classification Model

## Overview
This project implements an ensemble machine learning model for binary classification using an ensemble voting classifier that combines Random Forest and Gradient Boosting algorithms.

## Project Structure
- `model.ipynb` - Jupyter notebook containing the complete ML pipeline
- `FINAL.csv` - Final dataset used for training and validation
- `README.md` - Project documentation

## Dataset
- **Source**: TRAIN.csv (loaded in the notebook)
- **Type**: Binary classification dataset
- **Target Column**: Class (0 or 1)
- **Data Preprocessing**: 
  - Missing value handling (mean imputation)
  - Invalid class values filtering
  - Stratified train-test split

## Models & Algorithms

### 1. Random Forest Classifier
- **Parameters**:
  - n_estimators: 200
  - random_state: 42
  - n_jobs: -1 (parallel processing)

### 2. Gradient Boosting Classifier
- **Parameters**:
  - n_estimators: 150
  - learning_rate: 0.05
  - random_state: 42

### 3. Ensemble Model
- **Type**: Soft Voting Classifier
- **Combines**: Random Forest + Gradient Boosting
- Uses probability averaging for final predictions

## Data Pipeline

### Step 1: Data Loading & Exploration
- Load training dataset
- Display dataset shape and first few rows
- Analyze class distribution
- Generate correlation heatmap

### Step 2: Data Cleaning
- Handle missing values (dropna for target, mean imputation for features)
- Filter invalid class values (keep only 0 or 1)
- Convert Class column to integer

### Step 3: Feature Engineering
- Extract features (X) and target (y)
- Stratified train-test split (80-20)

### Step 4: Model Training
- Train Random Forest on training data
- Train Gradient Boosting on training data
- Train ensemble voting classifier

### Step 5: Validation & Evaluation
- Generate predictions on validation set
- Calculate model metrics

## Performance Metrics

### Evaluation Metrics Used
- **Accuracy**: Overall correctness of predictions
- **F1 Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under the Receiver Operating Characteristic curve

### Visualizations
1. **Correlation Heatmap**: Feature correlation analysis
2. **Confusion Matrix**: True positives, true negatives, false positives, false negatives
3. **ROC Curve**: Trade-off between TPR and FPR
4. **Feature Importance**: Top 15 most important features from Random Forest

## Requirements
```
pandas
numpy
matplotlib
seaborn
scikit-learn
```

## Usage

### Running the Model
1. Ensure `TRAIN.csv` is available in the same directory
2. Open `model.ipynb` in Jupyter Notebook or VS Code
3. Execute cells sequentially:
   - Import libraries
   - Load and explore data
   - Clean and preprocess data
   - Train models
   - Evaluate and visualize results

### Key Sections
- **Cells 1-6**: Data loading and exploration
- **Cells 7-9**: Data preprocessing and feature selection
- **Cells 10-15**: Model definition and training
- **Cells 16+**: Validation, evaluation, and visualizations

## Model Performance

The ensemble model provides:
- Improved accuracy through voting mechanism
- Soft voting uses probability averaging for robustness
- ROC-AUC score indicates model's ability to distinguish between classes
- Confusion matrix visualizes misclassification patterns
- Feature importance identifies key predictive variables

## Notes
- Data is split with stratified sampling to maintain class distribution
- Missing values are handled with mean imputation
- Random state is set to 42 for reproducibility
- Models use parallel processing (n_jobs=-1) for faster training

## Author
IEEE Project

