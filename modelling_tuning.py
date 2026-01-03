"""
Model Training Script with MLflow - Skilled Level (Manual Logging + Hyperparameter Tuning)
Author: AsahDicoding
Description: Training Random Forest dengan hyperparameter tuning dan manual logging
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             classification_report, confusion_matrix, roc_auc_score)
import mlflow
import mlflow.sklearn
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os


def load_preprocessed_data(data_dir='../Eksperimen_SML_AsahDicoding/preprocessing/iris_preprocessing'):
    """
    Load preprocessed data
    
    Args:
        data_dir (str): Directory yang berisi preprocessed data
        
    Returns:
        tuple: X_train, X_test, y_train, y_test
    """
    print("Loading preprocessed data...")
    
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


def perform_hyperparameter_tuning(X_train, y_train):
    """
    Perform hyperparameter tuning menggunakan GridSearchCV
    
    Args:
        X_train: Training features
        y_train: Training target
        
    Returns:
        Best model and best parameters
    """
    print("\nPerforming hyperparameter tuning...")
    
    # Define parameter grid
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [5, 10,]
    }
    
    # Base model
    rf = RandomForestClassifier(random_state=42)
    
    # GridSearchCV
    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=5,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    print(f"\nBest parameters: {grid_search.best_params_}")
    print(f"Best cross-validation score: {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_, grid_search.best_params_, grid_search.cv_results_


def evaluate_model(model, X_train, X_test, y_train, y_test):
    """
    Evaluate model performance dengan berbagai metrics
    
    Args:
        model: Trained model
        X_train: Training features
        X_test: Test features
        y_train: Training target
        y_test: Test target
        
    Returns:
        dict: Dictionary of metrics
    """
    print("\nEvaluating model...")
    
    # Predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Metrics untuk training set
    train_accuracy = accuracy_score(y_train, y_train_pred)
    train_precision = precision_score(y_train, y_train_pred, average='weighted')
    train_recall = recall_score(y_train, y_train_pred, average='weighted')
    train_f1 = f1_score(y_train, y_train_pred, average='weighted')
    
    # Metrics untuk test set
    test_accuracy = accuracy_score(y_test, y_test_pred)
    test_precision = precision_score(y_test, y_test_pred, average='weighted')
    test_recall = recall_score(y_test, y_test_pred, average='weighted')
    test_f1 = f1_score(y_test, y_test_pred, average='weighted')
    
    print("\nTraining Metrics:")
    print(f"  Accuracy: {train_accuracy:.4f}")
    print(f"  Precision: {train_precision:.4f}")
    print(f"  Recall: {train_recall:.4f}")
    print(f"  F1 Score: {train_f1:.4f}")
    
    print("\nTest Metrics:")
    print(f"  Accuracy: {test_accuracy:.4f}")
    print(f"  Precision: {test_precision:.4f}")
    print(f"  Recall: {test_recall:.4f}")
    print(f"  F1 Score: {test_f1:.4f}")
    
    print("\nClassification Report (Test Set):")
    print(classification_report(y_test, y_test_pred))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_test_pred)
    print("\nConfusion Matrix (Test Set):")
    print(cm)
    
    return {
        'train_accuracy': train_accuracy,
        'train_precision': train_precision,
        'train_recall': train_recall,
        'train_f1': train_f1,
        'test_accuracy': test_accuracy,
        'test_precision': test_precision,
        'test_recall': test_recall,
        'test_f1': test_f1,
        'confusion_matrix': cm
    }


def plot_confusion_matrix(cm, classes, filename='confusion_matrix.png'):
    """
    Plot confusion matrix
    
    Args:
        cm: Confusion matrix
        classes: Class labels
        filename: Output filename
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f"Confusion matrix plot saved to {filename}")


def plot_feature_importance(model, feature_names, filename='feature_importance.png'):
    """
    Plot feature importance
    
    Args:
        model: Trained model
        feature_names: List of feature names
        filename: Output filename
    """
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(10, 6))
    plt.bar(range(len(importances)), importances[indices])
    plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45)
    plt.title('Feature Importance')
    plt.xlabel('Features')
    plt.ylabel('Importance')
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f"Feature importance plot saved to {filename}")


def main():
    """
    Main function untuk training pipeline dengan Manual Logging dan Hyperparameter Tuning
    """
    print("="*70)
    print("MLflow Model Training Pipeline - Skilled (Manual Logging + Tuning)")
    print("="*70)
    
    # Set MLflow tracking URI (local)
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("iris_classification_skilled")
    
    # Load data
    X_train, X_test, y_train, y_test = load_preprocessed_data()
    
    # Start MLflow run
    with mlflow.start_run(run_name=f"rf_tuned_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
        
        print("\nMLflow Manual Logging enabled")
        
        # Hyperparameter tuning
        best_model, best_params, cv_results = perform_hyperparameter_tuning(X_train, y_train)
        
        # Log hyperparameters (sama dengan autolog)
        for param, value in best_params.items():
            mlflow.log_param(param, value)
        
        mlflow.log_param("tuning_method", "GridSearchCV")
        mlflow.log_param("cv_folds", 5)
        mlflow.log_param("data_source", "iris_preprocessed")
        mlflow.log_param("train_samples", len(X_train))
        mlflow.log_param("test_samples", len(X_test))
        
        # Evaluate model
        metrics = evaluate_model(best_model, X_train, X_test, y_train, y_test)
        
        # Log metrics (sama dengan autolog)
        mlflow.log_metric("training_accuracy_score", metrics['train_accuracy'])
        mlflow.log_metric("training_precision_score", metrics['train_precision'])
        mlflow.log_metric("training_recall_score", metrics['train_recall'])
        mlflow.log_metric("training_f1_score", metrics['train_f1'])
        
        mlflow.log_metric("test_accuracy_score", metrics['test_accuracy'])
        mlflow.log_metric("test_precision_score", metrics['test_precision'])
        mlflow.log_metric("test_recall_score", metrics['test_recall'])
        mlflow.log_metric("test_f1_score", metrics['test_f1'])
        
        # Plot confusion matrix
        classes = sorted(y_test.unique())
        plot_confusion_matrix(metrics['confusion_matrix'], classes)
        mlflow.log_artifact('confusion_matrix.png')
        
        # Plot feature importance
        feature_names = X_train.columns.tolist()
        plot_feature_importance(best_model, feature_names)
        mlflow.log_artifact('feature_importance.png')
        
        # Log model (sama dengan autolog)
        mlflow.sklearn.log_model(
            best_model,
            "model",
            input_example=X_train.iloc[:5],
            signature=mlflow.models.infer_signature(X_train, best_model.predict(X_train))
        )
        
        # Get run info
        run = mlflow.active_run()
        print(f"\nMLflow Run ID: {run.info.run_id}")
        print(f"Artifact URI: {run.info.artifact_uri}")
        
    print("\n" + "="*70)
    print("Training with hyperparameter tuning completed successfully!")
    print("="*70)
    print("\nTo view results, run:")
    print("  mlflow ui")
    print("Then open: http://localhost:5000")


if __name__ == "__main__":
    main()
