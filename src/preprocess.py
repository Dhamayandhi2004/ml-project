import pandas as pd
import re
import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

analyzer = SentimentIntensityAnalyzer()

def load_data(filepath):
    df = pd.read_csv(filepath, encoding="latin-1", header=None)
    df.columns = ["sentiment", "id", "date", "query", "user", "text"]
    df = df[["sentiment", "text"]]
    df['sentiment'] = df['sentiment'].map({0: "negative", 2: "neutral", 4: "positive"})
    return df

def clean_text(s):
    s = s.lower()
    s = re.sub(r"http\S+", "", s)
    s = re.sub(r"@\S+", "", s)
    s = re.sub(r"#\S+", "", s)
    return s.strip()

def get_text_sentiment(text):
    """Get sentiment score from text (including emoticons) using VADER"""
    scores = analyzer.polarity_scores(text)
    return scores['compound']

def preprocess(df):
    df['text_clean'] = df['text'].apply(clean_text)
    df['emoji_sentiment'] = df['text'].apply(get_text_sentiment)
    return df