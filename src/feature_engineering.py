# feature_engineering.py
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from collections import Counter
import re

class MultiViewFeatureExtractor:
    def __init__(self, max_len=100, max_features=10000):
        self.max_len = max_len
        self.max_features = max_features
        self.word_to_idx = {}
        self.idx_to_word = {}
        self.scaler = StandardScaler()
        self.fitted = False
        
    def build_vocab(self, texts):
        """Build vocabulary from texts"""
        word_counts = Counter()
        for text in texts:
            words = text.lower().split()
            word_counts.update(words)
        
        # Keep top max_features words
        most_common = word_counts.most_common(self.max_features - 2)  # Reserve 0 for padding, 1 for unknown
        
        self.word_to_idx = {'<PAD>': 0, '<UNK>': 1}
        self.idx_to_word = {0: '<PAD>', 1: '<UNK>'}
        
        for idx, (word, count) in enumerate(most_common, start=2):
            self.word_to_idx[word] = idx
            self.idx_to_word[idx] = word
    
    def texts_to_sequences(self, texts):
        """Convert texts to sequences of indices"""
        sequences = []
        for text in texts:
            words = text.lower().split()
            sequence = [self.word_to_idx.get(word, 1) for word in words]  # 1 is <UNK>
            sequences.append(sequence)
        return sequences
    
    def pad_sequences(self, sequences):
        """Pad sequences to max_len"""
        padded = np.zeros((len(sequences), self.max_len), dtype=np.int64)
        for i, seq in enumerate(sequences):
            length = min(len(seq), self.max_len)
            padded[i, :length] = seq[:length]
        return padded
        
    def fit(self, texts, vader_features):
        """Fit the feature extractor"""
        self.build_vocab(texts)
        self.scaler.fit(vader_features)
        self.fitted = True
        
    def extract_linguistic_features(self, texts):
        """Extract linguistic features from text"""
        features = []
        for text in texts:
            feat = [
                len(text.split()),  # Word count
                len(text),  # Character count
                text.count('!'),  # Exclamation marks
                text.count('?'),  # Question marks
                text.count('...'),  # Ellipsis
                1 if any(word.isupper() and len(word) > 1 for word in text.split()) else 0  # Has uppercase words
            ]
            features.append(feat)
        return np.array(features, dtype=np.float32)
    
    def transform(self, texts, vader_features):
        """Transform texts to multi-view features"""
        if not self.fitted:
            raise ValueError("Feature extractor must be fitted first")
            
        # View 1: Text sequences
        sequences = self.texts_to_sequences(texts)
        text_features = self.pad_sequences(sequences)
        
        # View 2: VADER features (normalized)
        vader_features_scaled = self.scaler.transform(vader_features)
        
        # View 3: Linguistic features
        linguistic_features = self.extract_linguistic_features(texts)
        
        return {
            'text': torch.tensor(text_features, dtype=torch.long),
            'vader': torch.tensor(vader_features_scaled, dtype=torch.float32),
            'linguistic': torch.tensor(linguistic_features, dtype=torch.float32)
        }
    
    def fit_transform(self, texts, vader_features):
        """Fit and transform in one step"""
        self.fit(texts, vader_features)
        return self.transform(texts, vader_features)