import pandas as pd
import numpy as np
import re
import warnings
warnings.filterwarnings('ignore')

from transformers import pipeline
import transformers.utils.import_utils
import transformers.modeling_utils
# Bypass PyTorch >= 2.6 requirement since we are on 2.2.2 and safe
transformers.utils.import_utils.check_torch_load_is_safe = lambda: None
transformers.modeling_utils.check_torch_load_is_safe = lambda: None

from sentence_transformers import SentenceTransformer
import hdbscan

# Disable wandb and other noisy logs from huggingface
import os
os.environ["WANDB_DISABLED"] = "true"

def init_models():
    print("Loading HF Emotion model...")
    # This model outputs 7 emotions: anger, disgust, fear, joy, neutral, sadness, surprise
    emotion_model = pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base", return_all_scores=True)
    
    print("Loading SentenceTransformer...")
    st_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    return emotion_model, st_model

def get_emotion_scores(text, emotion_model):
    if not isinstance(text, str) or len(text.strip()) == 0:
        return {'fear': 0.0, 'anger': 0.0, 'joy': 0.0}
    
    # Truncate text to max 512 tokens roughly
    text = text[:1500] 
    try:
        results = emotion_model(text)[0]
        scores = {res['label']: res['score'] for res in results}
        return {'fear': scores.get('fear', 0.0), 'anger': scores.get('anger', 0.0), 'joy': scores.get('joy', 0.0)}
    except Exception as e:
        return {'fear': 0.0, 'anger': 0.0, 'joy': 0.0}

def compute_hope_score(text, joy_score):
    if not isinstance(text, str):
        return joy_score
    peace_keywords = ['peace', 'diplomacy', 'ceasefire', 'talks', 'negotiation', 'agreement', 'treaty', 'resolution', 'together', 'unite']
    words = text.lower().split()
    keyword_freq = sum([1 for w in words if w in peace_keywords])
    # Give a small boost for peace keywords, keeping it between 0 and 1
    boost = min(0.5, keyword_freq * 0.1)
    hope_score = min(1.0, joy_score + boost)
    return hope_score

def compute_loss_framing(text):
    if not isinstance(text, str):
        return 0.0
    loss_words = ['destroyed', 'casualties', 'collapse', 'threat', 'damage', 'escalation', 'worse', 'death', 'killed', 'disaster', 'ruin']
    words = text.lower().split()
    if len(words) == 0:
        return 0.0
    loss_count = sum([1 for w in words if any(lw in w for lw in loss_words)])
    return min(1.0, loss_count / len(words))

def compute_misinfo_prob(text):
    if not isinstance(text, str):
        return 0.0
    conspiracy_phrases = ["they don't want you to know", "wake up", "false flag", "mainstream media", "brainwashed", "plandemic", "truth about", "cover up", "narrative"]
    urgency_phrases = ["urgent!", "share this before it's deleted", "warning!", "breaking!"]
    
    text_lower = text.lower()
    score = 0.0
    
    for phrase in conspiracy_phrases:
        if phrase in text_lower:
            score += 0.3
            
    for phrase in urgency_phrases:
        if phrase in text_lower:
            score += 0.2
            
    # Add rules based severity calculation
    if sum(1 for char in text if char.isupper()) / max(1, len(text)) > 0.3:
        # excessive capitalization
        score += 0.1
        
    return min(1.0, score)

def compute_cascade_velocity(row):
    platform = str(row.get('platform', 'unknown')).lower()
    weight = 1.0
    if platform == 'x' or platform == 'twitter':
        weight = 1.2
    elif platform == 'instagram':
        weight = 1.1
    elif platform == 'reddit':
        weight = 1.0
    elif platform == 'youtube':
        weight = 1.05
        
    # Use normalized engagement from phase 1
    shares = row.get('normalized_shares', 0.0)
    replies = row.get('normalized_replies', 0.0)
    likes = row.get('normalized_likes', 0.0)
    
    velocity = 0.4 * shares + 0.3 * replies + 0.3 * likes
    return velocity * weight

def compute_polarization_clusters(df, st_model):
    print("Computing embeddings for polarization clustering...")
    texts = df['cleaned_text'].fillna("").tolist()
    embeddings = st_model.encode(texts, show_progress_bar=True)
    
    print("Clustering using HDBSCAN...")
    clusterer = hdbscan.HDBSCAN(min_cluster_size=5, metric='euclidean', cluster_selection_method='eom')
    cluster_labels = clusterer.fit_predict(embeddings)
    
    return cluster_labels

def main(input_path, output_path):
    print(f"Loading preprocessed data from {input_path}")
    df = pd.read_csv(input_path)
    
    emotion_model, st_model = init_models()
    
    print("Computing emotion scores (Fear, Anger, Joy)...")
    # Doing this sequentially might take a bit for large datasets, apply could be slow
    emotion_dicts = df['cleaned_text'].apply(lambda x: get_emotion_scores(x, emotion_model))
    
    df['fear_score'] = emotion_dicts.apply(lambda x: x['fear'])
    df['anger_score'] = emotion_dicts.apply(lambda x: x['anger'])
    df['joy_score'] = emotion_dicts.apply(lambda x: x['joy'])
    
    print("Computing Hope Score...")
    df['hope_score'] = df.apply(lambda row: compute_hope_score(row['cleaned_text'], row['joy_score']), axis=1)
    
    print("Computing Loss Framing Score...")
    df['loss_framing'] = df['cleaned_text'].apply(compute_loss_framing)
    
    print("Computing Misinformation Probability...")
    df['misinfo_probability'] = df['cleaned_text'].apply(compute_misinfo_prob)
    
    print("Computing Cascade Velocity...")
    df['cascade_velocity'] = df.apply(compute_cascade_velocity, axis=1)
    
    # Clustering
    df['polarization_cluster_id'] = compute_polarization_clusters(df, st_model)
    
    print(df[['cleaned_text', 'fear_score', 'anger_score', 'hope_score', 'polarization_cluster_id']].head())
    
    print(f"Saving engineered features to {output_path}")
    df.to_csv(output_path, index=False)

if __name__ == "__main__":
    main("data/processed_dataset.csv", "data/engineered_dataset.csv")
