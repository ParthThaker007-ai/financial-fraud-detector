import pandas as pd
import numpy as np
import os

def generate_fraud_data(n_samples=1000000):
    np.random.seed(42)
    print(f"Generating {n_samples} financial transactions...")
    
    data = {
        'transaction_id': range(n_samples),
        'amount': np.round(np.random.exponential(scale=100, size=n_samples), 2),
        'hour_of_day': np.random.randint(0, 24, size=n_samples),
        'is_international': np.random.choice([0, 1], size=n_samples, p=[0.9, 0.1]),
        'merchant_category': np.random.choice(['Retail', 'Online', 'Travel', 'Food', 'Transfer'], size=n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Logic: Fraud is rare but follows specific patterns (features)
    # Higher fraud probability for high international amounts at 3 AM
    fraud_score = (
        (df['amount'] > 800) * 0.4 + 
        (df['is_international'] == 1) * 0.3 + 
        ((df['hour_of_day'] >= 2) & (df['hour_of_day'] <= 5)) * 0.3
    )
    
    df['is_fraud'] = (np.random.random(n_samples) < (fraud_score * 0.02)).astype(int)
    
    os.makedirs('data/raw', exist_ok=True)
    df.to_csv('data/raw/transactions.csv', index=False)
    print(f"✅ Data Created. Found {df['is_fraud'].sum()} fraudulent cases in 1M rows.")

if __name__ == "__main__":
    generate_fraud_data()