"""
Model Training Script with MLflow - Basic Level
Author: AsahDicoding
Description: Training Random Forest model untuk Iris classification menggunakan MLflow Autolog
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import classification_report, confusion_matrix
import mlflow
import mlflow.sklearn
from datetime import datetime
import pickle
import os


def load_preprocessed_data(data_dir=None):
    """
    Load preprocessed data
    
    Args:
        data_dir (str): Directory yang berisi preprocessed data
        
    Returns:
        tuple: X_train, X_test, y_train, y_test
    """
    print("Loading preprocessed data...")
    
    # Get the script's directory and construct absolute path
    if data_dir is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        data_dir = os.path.join(script_dir, '..', 'Eksperimen_SML_AsahDicoding', 'preprocessing', 'iris_preprocessing')
        data_dir = os.path.normpath(data_dir)
    
    train_path = os.path.join(data_dir, 'iris_train_preprocessed.csv')
    test_path = os.path.join(data_dir, 'iris_test_preprocessed.csv')
    
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    X_train = train_df.drop(columns=['species'])
    y_train = train_df['species']
    X_test = test_df.drop(columns=['species'])
    y_test = test_df['species']
    
    print(f"Train set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    
    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train, random_state=42):
    """
    Train Random Forest model
    
    Args:
        X_train: Training features
        y_train: Training target
        random_state: Random state untuk reproducibility
        
    Returns:
        Trained model
    """
    print("\nTraining Random Forest model...")
    
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=random_state
    )
    
    model.fit(X_train, y_train)
    print("Model training completed.")
    
    return model


def evaluate_model(model, X_test, y_test):
    """
    Evaluate model performance
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test target
        
    Returns:
        dict: Dictionary of metrics
    """
    print("\nEvaluating model...")
    
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }


def main():
    """
    Main function untuk training pipeline dengan MLflow Autolog
    """
    print("="*70)
    print("MLflow Model Training Pipeline - Basic (Autolog)")
    print("="*70)
    
    # Set MLflow tracking URI (local)
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("iris_classification_basic")
    
    # Load data
    X_train, X_test, y_train, y_test = load_preprocessed_data()
    
    # Start MLflow run
    with mlflow.start_run(run_name=f"rf_basic_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
        
        # Enable autolog for sklearn
        mlflow.sklearn.autolog(
            log_input_examples=True,
            log_model_signatures=True,
            log_models=True
        )
        
        print("\nMLflow Autolog enabled for sklearn")
        
        # Train model
        model = train_model(X_train, y_train)
        
        # Evaluate model
        metrics = evaluate_model(model, X_test, y_test)
        
        # Log additional parameters (autolog sudah log hyperparameters)
        mlflow.log_param("data_source", "iris_preprocessed")
        mlflow.log_param("train_samples", len(X_train))
        mlflow.log_param("test_samples", len(X_test))
        
        # Get run info
        run = mlflow.active_run()
        print(f"\nMLflow Run ID: {run.info.run_id}")
        print(f"Artifact URI: {run.info.artifact_uri}")
        
    print("\n" + "="*70)
    print("Training completed successfully!")
    print("="*70)
    print("\nTo view results, run:")
    print("  mlflow ui")
    print("Then open: http://localhost:5000")


if __name__ == "__main__":
    main()
