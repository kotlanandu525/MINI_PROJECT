import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import os
import pickle

class HeartStrokeModel:
    def __init__(self, data_path="data/heart.csv"):
        self.data_path = data_path
        self.model = None
        self.scaler = None
        self.accuracy = 0.0
        self.feature_names = [
            'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 
            'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
        ]
        
    def load_and_train(self):
        """Loads data, preprocesses, and trains the Random Forest model."""
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Dataset not found at {self.data_path}")
            
        df = pd.read_csv(self.data_path)
        
        X = df.drop("target", axis=1)
        y = df["target"]
        
        # Ensure correct feature order
        X = X[self.feature_names]
        
        # Scaling
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )
        
        # Train
        self.model = RandomForestClassifier(n_estimators=200, random_state=42)
        self.model.fit(X_train, y_train)
        
        # Metrics
        y_pred = self.model.predict(X_test)
        self.accuracy = accuracy_score(y_test, y_pred)
        
        return self.accuracy

    def predict(self, input_features):
        """
        Predicts stroke risk for a given set of features.
        input_features: dict containing all 13 clinical features
        """
        if self.model is None or self.scaler is None:
            self.load_and_train()
            
        # Convert dict to array in correct order
        data = np.array([[input_features[f] for f in self.feature_names]])
        
        # Scale
        data_scaled = self.scaler.transform(data)
        
        # Predict
        prediction = self.model.predict(data_scaled)[0]
        probability = self.model.predict_proba(data_scaled)[0][1]
        
        return {
            "prediction": int(prediction),
            "probability": float(probability),
            "risk_level": "High" if prediction == 1 else "Low"
        }

    def get_feature_importance(self):
        """Returns feature importance scores for visualization."""
        if self.model is None:
            return None
            
        importance = self.model.feature_importances_
        return pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': importance
        }).sort_values(by='Importance', ascending=False)

    def get_dataset_stats(self):
        """Returns basic statistics of the training dataset."""
        df = pd.read_csv(self.data_path)
        return {
            "total_samples": len(df),
            "positive_cases": int(df['target'].sum()),
            "negative_cases": int(len(df) - df['target'].sum()),
            "averages": {
                "high_risk": df[df['target'] == 1].mean().to_dict(),
                "low_risk": df[df['target'] == 0].mean().to_dict()
            }
        }
