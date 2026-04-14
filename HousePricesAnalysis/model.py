"""
House Prices Prediction Model
Random Forest ve Gradient Boosting modelleri ile ev fiyat tahmini
"""

import pandas as pd
import numpy as np
import kagglehub
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# Load dataset from Kaggle
def load_data():
    path = kagglehub.dataset_download("yasserh/housing-prices-dataset")
    csv_path = os.path.join(path, "Housing.csv")
    raw_dataset = pd.read_csv(csv_path)
    return raw_dataset

# Preprocess dataset
def preprocess_data(raw_dataset):
    # Copy dataset
    data = raw_dataset.copy()
    
    # Create dummy variables for furnishing status
    data = pd.get_dummies(data, columns=["furnishingstatus"])
    
    # Rename columns
    data = data.rename(columns={"furnishingstatus_furnished": "furnished",
                        "furnishingstatus_semi-furnished": "semi_furnished",
                        "furnishingstatus_unfurnished": "unfurnished" })
    # Encode binary columns
    binarycolumns = ["mainroad", "guestroom", "basement", "hotwaterheating", "airconditioning", "prefarea", "furnished", "semi_furnished", "unfurnished"]
    data[binarycolumns] = data[binarycolumns].replace({
        "yes": 1, "no": 0, True:1, False:0})
    # Drop columns with low importance and consider multicollinearity
    data = data.drop(columns=["unfurnished", "hotwaterheating"])
    
    return data

# features and target split
def prepare_features(data):
    # Target: price
    y = data["price"]
    
    # Features: all columns other than price
    X = data.drop(columns=["price"])
    
    return X, y

# model train and test function
def train_and_evaluate_model(model, model_name, X_train, X_test, y_train, y_test):
    """Train and evaluate model"""
    print(f"\nTraining {model_name} model...")
    
    # Model training
    model.fit(X_train, y_train)
    
    # Predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Metrics
    train_mae = mean_absolute_error(y_train, y_train_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    
    # Results
    print(f"\n{model_name} results:")
    print("---------------------------------" )
    print(f"Train MAE:  {train_mae:.2f}")
    print(f"Test MAE:   {test_mae:.2f}")
    print(f"Train R²:   {train_r2:.4f}")
    print(f"Test R²:    {test_r2:.4f}")
    print("---------------------------------" )
    
    return {
        "model": model,
        "model_name": model_name,
        "train_mae": train_mae,
        "test_mae": test_mae,
        "train_r2": train_r2,
        "test_r2": test_r2,
        "y_test_pred": y_test_pred
    }

#Comparing models
def compare_models(results):
    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    
    comparison_df = pd.DataFrame({
        "Model": [r["model_name"] for r in results],
        "Test MAE": [r["test_mae"] for r in results],
        "Test R²": [r["test_r2"] for r in results]
    })
    
    print(comparison_df.to_string(index=False))
    
    # best model is choosen according to R² score
    best_model_idx = comparison_df["Test R²"].idxmax()
    best_model_name = comparison_df.loc[best_model_idx, "Model"]
    
    print(f"\nBest model (according to R² score): {best_model_name}")
    print(f"R² Skoru: {comparison_df.loc[best_model_idx, 'Test R²']:.4f}")
    
    return results[best_model_idx]


def feature_importance_analysis(model, feature_names, model_name):
    # Feature importance analysis
    print("-----------Feature Importance-------------" )
    
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:10]
    
    for i in indices:
        print(f"{feature_names[i]:20s}: {importances[i]:.4f}")


def main():
    # Main function to run the entire pipeline
    print("HOUSE PRICES PREDICTION MODEL")
    
    # 1. Load data
    raw_dataset = load_data()
    print(f"Data loaded: {raw_dataset.shape[0]} rows, {raw_dataset.shape[1]} columns")
    
    # 2. Preprocess data
    data = preprocess_data(raw_dataset)
    print(f"Preprocessed data: {data.shape[0]} rows, {data.shape[1]} columns")  
    
    # 3. Prepare features and target
    X, y = prepare_features(data)
    print(f"Feature sayısı: {X.shape[1]}")

    # 4. Train/Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Train set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # 5. models: random forest and gradient boosting
    """
    Since the dataset is tabular, tree-based ensemble methods
        such as Random Forest and Gradient Boosting 
        were preferred over CNN-based models.
    """
    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        )
    }
    
    # 6. Train and evaluate models
    results = []
    
    for model_name, model in models.items():
        result = train_and_evaluate_model(
            model, model_name, X_train, X_test, y_train, y_test
        )
        results.append(result)
        
        # Feature importance analizi
        feature_importance_analysis(model, X.columns, model_name)
    

    # 7. Compare models
    best_result = compare_models(results)
    


    # 8. Best model save 
    joblib.dump(best_result["model"], f"best_model_{best_result['model_name'].lower().replace(' ', '_')}.pkl")
    print("Model saved!")
    


if __name__ == "__main__":
    main()
