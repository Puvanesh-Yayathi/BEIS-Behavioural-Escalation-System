import pandas as pd
import numpy as np
import re
import emoji
from sklearn.preprocessing import MinMaxScaler
import os

def clean_text(text):
    if not isinstance(text, str):
        return ""
    # Lowercase
    text = text.lower()
    # Remove URLs
    text = re.sub(r'http\S+|www\.\S+', '', text)
    # Normalize emojis (convert to text representation)
    text = emoji.demojize(text)
    # Remove emojis (optional, but demojize turns 😭 into :loudly_crying_face:)
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def normalize_engagement(df):
    scaler = MinMaxScaler()
    engagement_cols = ['likes', 'shares', 'replies']
    
    # Fill missing values with 0
    for col in engagement_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)
            df[f'normalized_{col}'] = scaler.fit_transform(df[[col]])
            
    return df

def process_data(file_path):
    print(f"Loading dataset from: {file_path}")
    df = pd.read_excel(file_path)
    
    print("Columns found:", df.columns.tolist())
    
    # Clean text
    print("Cleaning text...")
    if 'raw_comment' in df.columns:
        df['cleaned_text'] = df['raw_comment'].apply(clean_text)
    else:
        print("Warning: 'raw_comment' column not found!")
        
    # Normalize engagement
    print("Normalizing engagement...")
    df = normalize_engagement(df)
    
    # Convert datetime to time-series format
    print("Converting datetime...")
    if 'datetime' in df.columns:
        df['timestamp'] = pd.to_datetime(df['datetime'])
        df['date'] = df['timestamp'].dt.date
    else:
        print("Warning: 'datetime' column not found!")
        
    return df

if __name__ == "__main__":
    input_path = "/Users/puvanesh/Downloads/advanced_realistic_social_war_dataset.xlsx"
    output_path = "data/processed_dataset.csv"
    
    os.makedirs("data", exist_ok=True)
    
    df = process_data(input_path)
    print(df.head())
    df.to_csv(output_path, index=False)
    print(f"Processed dataset saved to: {output_path}")
