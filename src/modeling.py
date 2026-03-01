import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

def aggregate_daily(df):
    print("Aggregating daily behavioural metrics...")
    # Ensure date is sorted
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values(by='date')
    
    daily = df.groupby('date').agg(
        avg_fear=('fear_score', 'mean'),
        avg_anger=('anger_score', 'mean'),
        avg_hope=('hope_score', 'mean'),
        avg_misinfo=('misinfo_probability', 'mean'),
        avg_cascade=('cascade_velocity', 'mean'),
        post_volume=('cleaned_text', 'count')
    ).reset_index()
    
    # Calculate rolling volatility of fear (3-day rolling window)
    daily['fear_volatility'] = daily['avg_fear'].rolling(window=3, min_periods=1).std().fillna(0)
    
    # Calculate polarization growth (using unique cluster count as a proxy for polarization fragmentation, 
    # or variance in emotion scores across the day)
    # We will compute inter-cluster variance from the raw df for each day
    daily_polarization = df.groupby('date').agg(
        unique_clusters=('polarization_cluster_id', 'nunique'),
        emotion_variance=('fear_score', 'var')
    ).reset_index()
    
    daily = pd.merge(daily, daily_polarization, on='date')
    # Polarization Growth: Change in unique clusters + emotion variance
    daily['polarization_growth'] = daily['unique_clusters'].pct_change().fillna(0) + daily['emotion_variance'].fillna(0)
    
    return daily

def compute_wbei(daily_df):
    print("Computing War Behavioural Escalation Index (WBEI)...")
    # WBEI = α1(Fear Surge) + α2(Anger Acceleration) + α3(Polarization Growth) + α4(Misinformation Density) + α5(Cascade Velocity)
    # Define surrogate weights for α
    alpha_fear = 0.25
    alpha_anger = 0.20
    alpha_polar = 0.20
    alpha_misinfo = 0.15
    alpha_cascade = 0.20
    
    # Fear Surge (change in fear + volatility)
    daily_df['fear_surge'] = daily_df['avg_fear'].pct_change().fillna(0) + daily_df['fear_volatility']
    # Anger Acceleration
    daily_df['anger_accel'] = daily_df['avg_anger'].diff().fillna(0)
    
    wbei_raw = (
        alpha_fear * daily_df['fear_surge'] +
        alpha_anger * daily_df['anger_accel'] +
        alpha_polar * daily_df['polarization_growth'] +
        alpha_misinfo * daily_df['avg_misinfo'] +
        alpha_cascade * daily_df['avg_cascade']
    )
    
    # Normalize WBEI to 0-100 scale using min-max scaling roughly over the dataset
    min_w = wbei_raw.min()
    max_w = wbei_raw.max()
    
    if max_w > min_w:
        daily_df['wbei_score'] = 100 * (wbei_raw - min_w) / (max_w - min_w)
    else:
        daily_df['wbei_score'] = 50.0
        
    return daily_df

def classify_state(row, threshold):
    # States: Stable, Tension Accumulation, Emotional Spike, Polarized Escalation, De-escalation
    wbei = row['wbei_score']
    fear_spike = row['fear_surge']
    if wbei > threshold + 15:
        return 'Polarized Escalation'
    elif fear_spike > 0.15 and wbei > threshold:
        return 'Emotional Spike'
    elif wbei > threshold - 10:
        return 'Tension Accumulation'
    elif row['wbei_score'] < 30 and row['anger_accel'] < 0:
        return 'De-escalation'
    else:
        return 'Stable'

def prepare_predictive_features(daily_df, threshold=70):
    print("Preparing predictive features for next 5-7 days...")
    # Escalation_Label = 1 if WBEI > threshold + volatility spike
    # We will create a target variable for +5 days
    daily_df['is_escalated'] = ((daily_df['wbei_score'] > threshold) & (daily_df['fear_volatility'] > 0.05)).astype(int)
    
    # Shift the target back 5 days to train the model to predict 5 days in advance
    daily_df['target_escalation_5d'] = daily_df['is_escalated'].shift(-5).fillna(0)
    
    # Define current behavioral state
    daily_df['current_state'] = daily_df.apply(lambda r: classify_state(r, threshold), axis=1)
    
    # Define next state (5 days out)
    daily_df['predicted_state_5d'] = daily_df['current_state'].shift(-5).fillna('Stable')
    
    return daily_df.dropna()

def train_models(df):
    from sklearn.preprocessing import LabelEncoder
    features = ['avg_fear', 'avg_anger', 'avg_hope', 'fear_volatility', 
                'polarization_growth', 'avg_misinfo', 'avg_cascade', 'wbei_score']
    
    X = df[features]
    y_prob = df['target_escalation_5d']
    
    # Map states to integers using LabelEncoder
    le = LabelEncoder()
    df['state_encoded'] = le.fit_transform(df['predicted_state_5d'])
    y_state = df['state_encoded']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y_prob, test_size=0.2, random_state=42, shuffle=False)
    
    print("Training XGBoost Escalation Probability Model...")
    xgb_escalation = xgb.XGBClassifier(eval_metric='logloss', random_state=42)
    xgb_escalation.fit(X_train, y_train)
    
    preds = xgb_escalation.predict(X_test)
    print("Probability Model Accuracy:", accuracy_score(y_test, preds))
    
    print("Training XGBoost State Classification Model...")
    # num_class is dynamically derived
    num_classes = len(le.classes_)
    xgb_state = xgb.XGBClassifier(eval_metric='mlogloss', objective='multi:softmax', num_class=num_classes, random_state=42)
    X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(X, y_state, test_size=0.2, random_state=42, shuffle=False)
    xgb_state.fit(X_train_s, y_train_s)
    
    state_preds = xgb_state.predict(X_test_s)
    print("State Model Accuracy:", accuracy_score(y_test_s, state_preds))
    
    os.makedirs("models", exist_ok=True)
    joblib.dump(xgb_escalation, "models/xgb_escalation.pkl")
    joblib.dump(xgb_state, "models/xgb_state.pkl")
    joblib.dump(le, "models/label_encoder.pkl")
    
    # Save feature names
    joblib.dump(features, "models/features.pkl")
    
    return xgb_escalation, xgb_state

def main(input_path, output_path):
    df = pd.read_csv(input_path)
    
    daily_df = aggregate_daily(df)
    daily_df = compute_wbei(daily_df)
    daily_df = prepare_predictive_features(daily_df)
    
    train_models(daily_df)
    
    daily_df.to_csv(output_path, index=False)
    print(f"Daily aggregated time-series saved to {output_path}")

if __name__ == "__main__":
    main("data/engineered_dataset.csv", "data/daily_timeseries.csv")
