"""
Model Training Script for Fraud Detection

This script trains a LightGBM gradient boosting model to detect fraudulent transactions.
It loads the preprocessed data, splits it into training and validation sets, trains the
model with optimized hyperparameters, evaluates performance, and saves the trained model.

The model uses LightGBM because it's fast, handles imbalanced data well, and performs
excellently on tabular data like transaction records.

Training Process:
1. Load processed data from data/processed directory
2. Separate features (input variables) from target (fraud label)
3. Split data into training (80%) and validation (20%) sets
4. Configure LightGBM with parameters optimized for fraud detection
5. Train the model with early stopping to prevent overfitting
6. Evaluate model performance on validation set
7. Display feature importance to understand what drives predictions
8. Save the trained model to models/model.pkl

Author: Project Team
Date: 2024
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
import pickle
from typing import Tuple
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Define paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_PROCESSED = PROJECT_ROOT / 'data' / 'processed'
MODELS_DIR = PROJECT_ROOT / 'models'
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def load_processed_data() -> Tuple[pd.DataFrame, pd.Series]:
    """
    Load the preprocessed data and separate it into features and target variable.
    
    This function reads the cleaned and feature-engineered data that was created by
    the features.py script. It then separates the data into:
    - Features: All the input variables the model will use to make predictions
    - Target: The fraud label (0 = not fraud, 1 = fraud) that we're trying to predict
    
    What happens:
    - Reads the processed CSV file
    - Extracts the 'isFraud' column as our target (what we want to predict)
    - Removes ID columns and datetime columns (we already extracted time features)
    - Removes any remaining non-numeric columns
    - Returns both the features and target separately
    
    Returns:
        A tuple containing (features_dataframe, target_series)
        Features are all the input variables, target is the fraud label
    
    Raises:
        FileNotFoundError: If processed data file doesn't exist
        ValueError: If the target column 'isFraud' is missing
    """
    logger.info("Loading processed training data...")
    
    # Path to the processed data file
    train_path = DATA_PROCESSED / 'train_processed.csv'
    
    # Check if the file exists - we need this to train the model
    if not train_path.exists():
        raise FileNotFoundError(
            f"Processed training data not found at {train_path}. "
            "Please run src/features.py first to generate processed data."
        )
    
    # Read the CSV file into a pandas DataFrame
    df = pd.read_csv(train_path)
    logger.info(f"Loaded processed data: {df.shape}")
    
    # Separate the data into features (inputs) and target (what we're predicting)
    if 'isFraud' in df.columns:
        # Extract the target column - this is what we want the model to predict
        target = df['isFraud']
        
        # Remove columns we don't need for training:
        # - isFraud: This is our target, not a feature
        # - TransactionID: Just an identifier, not useful for prediction
        # - TransactionDT: We already extracted time features from this
        columns_to_drop = ['isFraud', 'TransactionID', 'TransactionDT']
        features = df.drop(columns_to_drop, axis=1, errors='ignore')
        
        # Remove any remaining non-numeric columns
        # Machine learning models need all features to be numbers
        object_cols = features.select_dtypes(include=['object', 'datetime64']).columns
        if len(object_cols) > 0:
            logger.info(f"Removing {len(object_cols)} non-numeric columns")
            for col in object_cols:
                features = features.drop(col, axis=1)
    else:
        raise ValueError("Target column 'isFraud' not found in processed data")
    
    logger.info(f"Features shape: {features.shape}, Target shape: {target.shape}")
    return features, target


def prepare_data(features: pd.DataFrame, target: pd.Series, test_size: float = 0.2, random_state: int = 42):
    """
    Split the data into training and validation sets.
    
    We need to split our data because we want to:
    - Train the model on one portion (training set)
    - Test the model on a different portion (validation set) to see how well it performs
      on data it hasn't seen before
    
    This is like studying for a test (training) and then taking the actual test (validation).
    We use 80% for training and 20% for validation by default.
    
    The 'stratify' parameter ensures both sets have the same proportion of fraud cases,
    which is important since fraud is rare (only about 3.5% of transactions).
    
    Args:
        features: All the input variables (columns) we'll use for prediction
        target: The fraud labels (0 or 1) we want to predict
        test_size: What fraction to use for validation (0.2 = 20%)
        random_state: Seed for random number generator (ensures reproducible splits)
        
    Returns:
        A tuple with four parts:
        - X_train: Features for training
        - X_val: Features for validation
        - y_train: Fraud labels for training
        - y_val: Fraud labels for validation
    """
    logger.info("Splitting data into train and validation sets...")
    
    # Use scikit-learn's train_test_split function
    # This randomly divides the data while maintaining the fraud/non-fraud ratio
    X_train, X_val, y_train, y_val = train_test_split(
        features, target, test_size=test_size, random_state=random_state, stratify=target
    )
    
    logger.info(f"Training set: {X_train.shape}, Validation set: {X_val.shape}")
    return X_train, X_val, y_train, y_val


def train_lightgbm_model(X_train: pd.DataFrame, y_train: pd.Series, 
                         X_val: pd.DataFrame, y_val: pd.Series) -> lgb.Booster:
    """
    Train a LightGBM gradient boosting model to detect fraudulent transactions.
    
    LightGBM is a machine learning algorithm that builds an ensemble of decision trees.
    Each tree learns from the mistakes of previous trees, gradually improving predictions.
    It's particularly good for fraud detection because:
    - It handles imbalanced data well (fraud is rare)
    - It's fast and memory-efficient
    - It can find complex patterns in transaction data
    
    The training process:
    1. Starts with initial predictions
    2. Builds trees that correct previous errors
    3. Stops early if performance stops improving (prevents overfitting)
    4. Returns the best model found during training
    
    Args:
        X_train: Input features for training (transaction characteristics)
        y_train: Fraud labels for training (0 = not fraud, 1 = fraud)
        X_val: Input features for validation (to check model performance)
        y_val: Fraud labels for validation (to compare predictions against)
        
    Returns:
        A trained LightGBM model that can predict fraud probability
    """
    logger.info("Training LightGBM model...")
    
    # Configure LightGBM with parameters tuned for fraud detection
    # These settings balance model performance with training speed
    params = {
        'objective': 'binary',  # We're predicting binary outcome (fraud or not)
        'metric': 'auc',  # Use AUC (Area Under Curve) to measure performance
        'boosting_type': 'gbdt',  # Gradient Boosting Decision Tree
        'num_leaves': 31,  # Number of leaves in each tree (controls complexity)
        'learning_rate': 0.05,  # How fast the model learns (lower = slower but more accurate)
        'feature_fraction': 0.8,  # Use 80% of features in each tree (prevents overfitting)
        'bagging_fraction': 0.8,  # Use 80% of data in each tree
        'bagging_freq': 5,  # Create new random sample every 5 trees
        'verbose': -1,  # Suppress detailed output during training
        'random_state': 42,  # For reproducibility
        'is_unbalance': True,  # Important: handles the fact that fraud is rare (3.5%)
    }
    
    # Convert our pandas DataFrames into LightGBM's internal data format
    # This format is optimized for fast training
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    # Train the model
    # This is where the actual learning happens - the algorithm builds decision trees
    # that learn patterns in the data to distinguish fraud from legitimate transactions
    model = lgb.train(
        params,  # The hyperparameters we configured above
        train_data,  # Data to train on
        valid_sets=[train_data, val_data],  # Data to evaluate on during training
        valid_names=['train', 'valid'],  # Names for the validation sets
        num_boost_round=1000,  # Maximum number of trees to build
        callbacks=[
            # Early stopping: Stop training if performance doesn't improve for 50 rounds
            # This prevents overfitting (memorizing training data instead of learning patterns)
            lgb.early_stopping(stopping_rounds=50, verbose=True),
            # Log progress every 100 rounds so we can see how training is going
            lgb.log_evaluation(period=100)
        ]
    )
    
    logger.info("Model training completed")
    return model


def evaluate_model(model: lgb.Booster, X_val: pd.DataFrame, y_val: pd.Series):
    """
    Evaluate how well the trained model performs on validation data.
    
    This function tests the model on data it hasn't seen during training to get
    an honest assessment of its performance. We calculate several metrics:
    
    - AUC Score: How well the model distinguishes fraud from non-fraud (0-1, higher is better)
    - Classification Report: Detailed breakdown of precision, recall, and F1-score
    - Confusion Matrix: Shows correct and incorrect predictions in a 2x2 table
    
    Args:
        model: The trained LightGBM model we want to evaluate
        X_val: Validation features (transaction data to predict on)
        y_val: True fraud labels for validation data (what we compare predictions against)
        
    Returns:
        The AUC score as a float (0-1 range)
    """
    logger.info("Evaluating model...")
    
    # Use the model to make predictions on validation data
    # The model outputs probabilities (0-1) indicating how likely each transaction is fraud
    y_pred_proba = model.predict(X_val, num_iteration=model.best_iteration)
    
    # Convert probabilities to binary predictions (0 or 1)
    # If probability >= 0.5, we predict fraud (1), otherwise not fraud (0)
    y_pred = (y_pred_proba >= 0.5).astype(int)
    
    # Calculate the Area Under Curve (AUC) score
    # This measures how well the model can distinguish fraud from non-fraud
    # 1.0 = perfect, 0.5 = random guessing, higher is better
    auc_score = roc_auc_score(y_val, y_pred_proba)
    logger.info(f"Validation AUC Score: {auc_score:.4f}")
    
    # Generate a detailed classification report
    # This shows precision, recall, and F1-score for both classes (fraud and non-fraud)
    logger.info("\nClassification Report:")
    logger.info(f"\n{classification_report(y_val, y_pred)}")
    
    # Create confusion matrix
    # This shows:
    # - True Negatives: Correctly identified non-fraud
    # - False Positives: Incorrectly flagged as fraud
    # - False Negatives: Missed fraud cases
    # - True Positives: Correctly identified fraud
    cm = confusion_matrix(y_val, y_pred)
    logger.info(f"\nConfusion Matrix:\n{cm}")
    
    return auc_score


def save_model(model: lgb.Booster, model_name: str = 'model.pkl'):
    """
    Save the trained model to disk so it can be used later without retraining.
    
    After training, we save the model using Python's pickle format. This allows us to:
    - Use the model for making predictions without retraining
    - Share the model with others
    - Deploy the model to production systems
    - Load it in dashboards or other applications
    
    The model is saved as a binary file (.pkl) in the models/ directory.
    
    Args:
        model: The trained LightGBM model object
        model_name: Filename to save the model as (default: 'model.pkl')
    """
    logger.info(f"Saving model to {MODELS_DIR / model_name}...")
    
    # Create the full file path
    model_path = MODELS_DIR / model_name
    
    # Save the model using pickle (Python's serialization format)
    # 'wb' means write in binary mode (required for pickle)
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    logger.info(f"Model saved successfully to {model_path}")


def get_feature_importance(model: lgb.Booster, feature_names: list, top_n: int = 20):
    """
    Identify which features are most important for fraud detection.
    
    Feature importance tells us which transaction characteristics the model relies on
    most when making predictions. This is valuable because:
    - It helps us understand what drives fraud detection
    - We can focus on improving the most important features
    - It provides interpretability (explaining why the model makes certain predictions)
    
    The importance is measured by "gain" - how much each feature contributes to
    reducing prediction error across all the decision trees.
    
    Args:
        model: The trained LightGBM model
        feature_names: List of all feature names (column names from our data)
        top_n: How many top features to display (default 20)
        
    Returns:
        A DataFrame sorted by importance, showing which features matter most
    """
    logger.info(f"\nTop {top_n} Feature Importances:")
    
    # Get importance scores from the model
    # 'gain' measures how much each feature contributes to reducing error
    importances = model.feature_importance(importance_type='gain')
    
    # Create a DataFrame to organize the results
    feature_importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)  # Sort from most to least important
    
    # Display the top N most important features
    logger.info(f"\n{feature_importance_df.head(top_n).to_string(index=False)}")
    
    return feature_importance_df


def main():
    """
    Main function that orchestrates the complete model training workflow.
    
    This function runs the entire training pipeline:
    1. Loads the preprocessed data
    2. Splits it into training and validation sets
    3. Trains the LightGBM model
    4. Evaluates model performance
    5. Analyzes which features are most important
    6. Saves the trained model for later use
    
    Run this script after preprocessing the data with features.py.
    """
    try:
        # Step 1: Load the cleaned and feature-engineered data
        features, target = load_processed_data()
        
        # Step 2: Split data into training (80%) and validation (20%) sets
        X_train, X_val, y_train, y_val = prepare_data(features, target)
        
        # Step 3: Train the LightGBM model
        # This is the core step where the model learns patterns in the data
        model = train_lightgbm_model(X_train, y_train, X_val, y_val)
        
        # Step 4: Evaluate how well the model performs
        # We test it on validation data to see how accurate it is
        auc_score = evaluate_model(model, X_val, y_val)
        
        # Step 5: Identify which features are most important
        # This helps us understand what the model is looking at
        feature_importance = get_feature_importance(model, features.columns.tolist())
        
        # Step 6: Save the trained model to disk
        # This allows us to use it later without retraining
        save_model(model)
        
        # Print summary of training results
        logger.info("\n" + "="*50)
        logger.info("Model training completed successfully!")
        logger.info(f"Final Validation AUC: {auc_score:.4f}")
        logger.info("="*50)
        
    except Exception as e:
        # If anything goes wrong, log the full error details
        logger.error(f"Error during model training: {str(e)}", exc_info=True)
        raise


if __name__ == '__main__':
    main()

