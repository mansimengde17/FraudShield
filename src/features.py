"""
Feature Engineering and Data Preprocessing Script

This script handles the complete data preprocessing pipeline for the fraud detection project.
It takes raw transaction data from Kaggle and transforms it into a format suitable for
machine learning model training.

Main steps:
1. Load raw CSV files from data/raw directory
2. Handle missing values using appropriate imputation strategies
3. Encode categorical variables into numeric format
4. Create new features from existing data (time-based, aggregations)
5. Save processed data to data/processed directory

Author: Project Team
Date: 2024
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import Tuple

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Define paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_RAW = PROJECT_ROOT / 'data' / 'raw'
DATA_PROCESSED = PROJECT_ROOT / 'data' / 'processed'
DATA_PROCESSED.mkdir(parents=True, exist_ok=True)


def load_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load the raw transaction data files from the data/raw directory.
    
    This function reads the training and test CSV files that were downloaded from Kaggle.
    The training file contains transactions with known fraud labels, while the test file
    contains transactions we need to predict on.
    
    What happens here:
    - Checks if the training data file exists
    - Reads the CSV file into a pandas DataFrame
    - Optionally loads test data if available
    - Returns both datasets for further processing
    
    Returns:
        Tuple containing (training_dataframe, test_dataframe)
        Test dataframe will be None if the file doesn't exist
    
    Raises:
        FileNotFoundError: If the training data file is missing
    """
    logger.info("Loading raw data files...")
    
    # Define the file paths where we expect to find the data
    train_path = DATA_RAW / 'train_transaction.csv'
    test_path = DATA_RAW / 'test_transaction.csv'
    
    # Check if training file exists - this is required
    if not train_path.exists():
        raise FileNotFoundError(
            f"Training data not found at {train_path}. "
            "Please download the IEEE-CIS dataset from Kaggle."
        )
    
    # Read the training CSV file into a pandas DataFrame
    # This creates a table-like structure we can work with
    train_df = pd.read_csv(train_path)
    logger.info(f"Loaded training data: {train_df.shape}")
    
    # Test data is optional, so check if it exists first
    if test_path.exists():
        test_df = pd.read_csv(test_path)
        logger.info(f"Loaded test data: {test_df.shape}")
    else:
        test_df = None
        logger.warning(f"Test data not found at {test_path}")
    
    return train_df, test_df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill in missing values in the dataset using appropriate strategies.
    
    Real-world data often has missing values (empty cells) that need to be filled
    before we can train a machine learning model. This function uses different
    strategies for different types of data:
    
    - For numbers: Uses the median (middle value) to fill gaps
    - For text/categories: Uses the most common value (mode) to fill gaps
    
    Why median for numbers? It's less affected by extreme values than the average.
    Why mode for categories? It's the most common category, so it's a reasonable guess.
    
    Args:
        df: The input data table with potentially missing values
        
    Returns:
        A new data table with all missing values filled in
    """
    logger.info("Handling missing values...")
    
    # Create a copy so we don't modify the original data
    df = df.copy()
    
    # Process numeric columns (columns with numbers)
    # We use median because it's robust to outliers
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        # Only process columns that actually have missing values
        if df[col].isnull().sum() > 0:
            # Calculate the median and fill missing values with it
            median_value = df[col].median()
            df.loc[:, col] = df[col].fillna(median_value)
    
    # Process categorical columns (columns with text/categories)
    # We use mode (most frequent value) as it makes sense for categories
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if df[col].isnull().sum() > 0:
            # Get the most common value, or use 'unknown' if no mode exists
            mode_values = df[col].mode()
            mode_value = mode_values[0] if len(mode_values) > 0 else 'unknown'
            df.loc[:, col] = df[col].fillna(mode_value)
    
    logger.info("Missing values handled")
    return df


def encode_categorical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert text and category columns into numbers that the model can understand.
    
    Machine learning models work with numbers, not text. This function converts
    categorical data (like "Visa", "Mastercard", "Debit") into numeric codes
    (like 0, 1, 2) so the model can process them.
    
    Example:
        Before: card_type = ["Visa", "Mastercard", "Visa", "Debit"]
        After:  card_type = [0, 1, 0, 2]
    
    This is called "label encoding" - each unique category gets a unique number.
    
    Args:
        df: Data table with text/category columns
        
    Returns:
        Data table with all categories converted to numbers
    """
    logger.info("Encoding categorical features...")
    
    # Work with a copy to avoid modifying original
    df = df.copy()
    
    # Import the label encoder tool from scikit-learn
    from sklearn.preprocessing import LabelEncoder
    
    # Find all columns that contain text/categories (not numbers)
    categorical_cols = df.select_dtypes(include=['object']).columns
    
    # Store encoders in case we need them later (for inverse transformation)
    label_encoders = {}
    
    # Process each categorical column
    for col in categorical_cols:
        # Skip ID columns - they're already unique identifiers
        if col != 'TransactionID':
            # Create a new encoder for this column
            le = LabelEncoder()
            # Convert to string first (handles any data type issues)
            # Then fit (learn the categories) and transform (convert to numbers)
            df[col] = le.fit_transform(df[col].astype(str))
            # Save the encoder in case we need to decode later
            label_encoders[col] = le
    
    logger.info(f"Encoded {len(categorical_cols)} categorical features")
    return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create new features from existing data to help the model make better predictions.
    
    Feature engineering is the process of creating new columns that might be more
    useful for prediction than the original columns. This function creates:
    
    1. Time-based features: Extract hour, day, day of week, month from timestamps
       - Fraud might happen more at certain times (e.g., late night)
       - Day of week patterns (weekends vs weekdays)
    
    2. Aggregation features: Combine multiple V-features into summaries
       - V features are anonymized transaction characteristics
       - Sum, mean, and count can reveal patterns in these features
    
    These new features often help the model find patterns it couldn't see in raw data.
    
    Args:
        df: Data table with original features
        
    Returns:
        Data table with additional engineered features added
    """
    logger.info("Creating engineered features...")
    
    df = df.copy()
    
    # Extract time-based information from transaction timestamps
    # The TransactionDT column contains Unix timestamps (seconds since 1970)
    if 'TransactionDT' in df.columns:
        # Convert the timestamp to a readable date/time format
        df['TransactionDT'] = pd.to_datetime(df['TransactionDT'], unit='s', errors='coerce')
        
        # Extract different time components that might be relevant for fraud detection
        # Hour of day: 0-23 (fraud might be more common at certain hours)
        df['TransactionHour'] = df['TransactionDT'].dt.hour
        
        # Day of month: 1-31 (some days might see more fraud)
        df['TransactionDay'] = df['TransactionDT'].dt.day
        
        # Day of week: 0=Monday, 6=Sunday (weekend patterns)
        df['TransactionDayOfWeek'] = df['TransactionDT'].dt.dayofweek
        
        # Month: 1-12 (seasonal patterns)
        df['TransactionMonth'] = df['TransactionDT'].dt.month
    
    # Create summary features from V-columns
    # V columns are anonymized features provided in the dataset
    # They represent various transaction characteristics
    v_cols = [col for col in df.columns if col.startswith('V')]
    
    if len(v_cols) > 0:
        # Sum of all V features for each transaction
        # This gives us a total "score" across all V characteristics
        df['V_sum'] = df[v_cols].sum(axis=1)
        
        # Average of all V features
        # This tells us the typical value across V features
        df['V_mean'] = df[v_cols].mean(axis=1)
        
        # Count how many V features are non-zero
        # This indicates how many V characteristics are "active" for this transaction
        df['V_count_nonzero'] = (df[v_cols] != 0).sum(axis=1)
    
    logger.info("Feature engineering completed")
    return df


def preprocess_data(train_df: pd.DataFrame, test_df: pd.DataFrame = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Main preprocessing pipeline.
    
    Args:
        train_df: Training DataFrame
        test_df: Optional test DataFrame
        
    Returns:
        Tuple of (processed_train_df, processed_test_df)
    """
    logger.info("Starting data preprocessing pipeline...")
    
    # Process training data
    train_processed = train_df.copy()
    train_processed = handle_missing_values(train_processed)
    train_processed = encode_categorical_features(train_processed)
    train_processed = create_features(train_processed)
    
    # Process test data if provided
    test_processed = None
    if test_df is not None:
        test_processed = test_df.copy()
        test_processed = handle_missing_values(test_processed)
        test_processed = encode_categorical_features(test_processed)
        test_processed = create_features(test_processed)
    
    logger.info("Preprocessing pipeline completed")
    return train_processed, test_processed


def save_processed_data(train_df: pd.DataFrame, test_df: pd.DataFrame = None):
    """
    Save processed datasets to disk.
    
    Args:
        train_df: Processed training DataFrame
        test_df: Optional processed test DataFrame
    """
    logger.info("Saving processed data...")
    
    train_path = DATA_PROCESSED / 'train_processed.csv'
    train_df.to_csv(train_path, index=False)
    logger.info(f"Saved processed training data to {train_path}")
    
    if test_df is not None:
        test_path = DATA_PROCESSED / 'test_processed.csv'
        test_df.to_csv(test_path, index=False)
        logger.info(f"Saved processed test data to {test_path}")


def main():
    """
    Main function that runs the complete preprocessing pipeline.
    
    This is the entry point when you run this script. It orchestrates the entire
    data preprocessing workflow:
    1. Load raw data files
    2. Clean and transform the data
    3. Save the processed data for model training
    
    Run this script before training the model to ensure data is properly prepared.
    """
    try:
        # Step 1: Load the raw CSV files from the data/raw directory
        train_df, test_df = load_data()
        
        # Step 2: Run the complete preprocessing pipeline
        # This handles missing values, encoding, and feature engineering
        train_processed, test_processed = preprocess_data(train_df, test_df)
        
        # Step 3: Save the cleaned data to data/processed directory
        # This processed data will be used for model training
        save_processed_data(train_processed, test_processed)
        
        logger.info("Feature engineering completed successfully!")
        
    except Exception as e:
        # If anything goes wrong, log the error with full details
        logger.error(f"Error during feature engineering: {str(e)}", exc_info=True)
        raise


if __name__ == '__main__':
    main()

