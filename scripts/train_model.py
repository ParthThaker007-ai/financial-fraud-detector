import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, average_precision_score
from sklearn.preprocessing import StandardScaler
import os

def train_fraud_model():
    # 1. Load Data
    if not os.path.exists('data/raw/transactions.csv'):
        print("Error: transactions.csv not found. Run data_generator.py first.")
        return
        
    df = pd.read_csv('data/raw/transactions.csv')
    
    # 2. Feature Engineering
    # Convert categories to numeric
    df = pd.get_dummies(df, columns=['merchant_category'])
    
    # Scale the 'amount' - ML models perform better when numbers are small
    scaler = StandardScaler()
    df['amount'] = scaler.fit_transform(df[['amount']])
    
    X = df.drop(['transaction_id', 'is_fraud'], axis=1)
    y = df['is_fraud']
    
    # 3. Stratified Split (Crucial for imbalanced data)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 4. The "Fraud-First" Model Configuration
    # We use a massive scale_pos_weight because fraud is so rare (~1 in 600)
    print("Training specialized Fraud Detection Model...")
    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        scale_pos_weight=500,  # Forces the model to prioritize the 0.5% fraud
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric='aucpr',
        random_state=42
    )
    
    model.fit(X_train, y_train)
    
    # 5. Evaluate with a Lower Probability Threshold
    # Default is 0.5, but for fraud, we often flag at 0.1 or 0.2
    y_probs = model.predict_proba(X_test)[:, 1]
    y_pred = (y_probs > 0.8).astype(int) # Catch more fraud by lowering the bar
    
    print("\n" + "="*40)
    print("   FIXED PERFORMANCE REPORT")
    print("="*40)
    print(classification_report(y_test, y_pred))
    
    auprc = average_precision_score(y_test, y_probs)
    print(f"Area Under PR Curve (AUPRC): {auprc:.4f}")
    
    # 6. Save the model
    os.makedirs('models', exist_ok=True)
    model.save_model('models/fraud_model.json')
    print("\n✅ Model saved to models/fraud_model.json")

if __name__ == "__main__":
    train_fraud_model()