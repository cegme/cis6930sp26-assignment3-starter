"""Data loading and preprocessing for the Adult Income dataset."""

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


ADULT_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"

COLUMN_NAMES = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country",
    "income",
]

PROTECTED_ATTRIBUTES = ["sex", "race"]


def load_adult_dataset(url=ADULT_URL):
    """Load the Adult Income dataset from UCI repository or local cache.

    Returns:
        pd.DataFrame: The raw dataset.
    """
    logger.info("Loading Adult Income dataset...")
    try:
        df = pd.read_csv(url, names=COLUMN_NAMES, sep=r",\s*", engine="python",
                         na_values="?")
    except Exception:
        logger.warning("Could not fetch from URL, trying local file data/adult.data")
        df = pd.read_csv("data/adult.data", names=COLUMN_NAMES, sep=r",\s*",
                         engine="python", na_values="?")
    df = df.dropna()
    logger.info(f"Loaded {len(df)} records")
    return df


def preprocess(df):
    """Preprocess the Adult dataset for classification.

    Encodes categorical features, extracts protected attributes,
    and creates binary labels.

    Args:
        df: Raw Adult dataset DataFrame.

    Returns:
        Tuple of (X, y, protected) where:
            X: np.ndarray of encoded features
            y: np.ndarray of binary labels (1 = >50K, 0 = <=50K)
            protected: dict mapping attribute names to np.ndarray of values
    """
    df = df.copy()

    # Binary target
    df["label"] = (df["income"] == ">50K").astype(int)

    # Save protected attributes before encoding
    protected = {
        "sex": df["sex"].values.copy(),
        "race": df["race"].values.copy(),
    }

    # Encode categorical columns
    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
    categorical_cols = [c for c in categorical_cols if c != "income"]
    encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    feature_cols = [c for c in df.columns if c not in ("income", "label")]
    X = df[feature_cols].values.astype(float)
    y = df["label"].values

    return X, y, protected


def get_train_test_split(X, y, protected, test_size=0.3, random_state=42):
    """Split data into train and test sets, preserving protected attribute alignment.

    Args:
        X: Feature array.
        y: Label array.
        protected: Dict of protected attribute arrays.
        test_size: Fraction of data for testing.
        random_state: Random seed.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test, protected_train, protected_test)
    """
    indices = np.arange(len(y))
    idx_train, idx_test = train_test_split(indices, test_size=test_size,
                                           random_state=random_state,
                                           stratify=y)

    X_train, X_test = X[idx_train], X[idx_test]
    y_train, y_test = y[idx_train], y[idx_test]

    protected_train = {k: v[idx_train] for k, v in protected.items()}
    protected_test = {k: v[idx_test] for k, v in protected.items()}

    logger.info(f"Train: {len(y_train)}, Test: {len(y_test)}")

    return X_train, X_test, y_train, y_test, protected_train, protected_test
