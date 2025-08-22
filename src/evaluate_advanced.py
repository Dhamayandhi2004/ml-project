# evaluate_advanced.py
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from scipy.stats import pearsonr
import matplotlib.pyplot as plt

class AdvancedEvaluator:
    def __init__(self, model, feature_extractor):
        self.model = model
        self.feature_extractor = feature_extractor
        
    def evaluate_emoticon_impact(self, test_data):
        """Evaluate model performance on texts with and without emoticons"""
        # Common emoticons to check
        emoticons = [':)', ':(', ':D', ':|', ';)', ':P', ':/']
        
        # Separate texts with and without emoticons
        with_emoticons = []
        without_emoticons = []
        
        for idx, text in enumerate(test_data['texts']):
            has_emoticon = any(emot in text for emot in emoticons)
            if has_emoticon:
                with_emoticons.append(idx)
            else:
                without_emoticons.append(idx)
        
        # Evaluate separately
        results = {
            'with_emoticons': self._evaluate_subset(test_data, with_emoticons),
            'without_emoticons': self._evaluate_subset(test_data, without_emoticons)
        }
        
        # Print comparison
        print("\n📊 EMOTICON IMPACT ANALYSIS")
        print("=" * 50)
        print(f"Texts with emoticons: {len(with_emoticons)} ({len(with_emoticons)/len(test_data['texts'])*100:.1f}%)")
        print(f"Accuracy: {results['with_emoticons']['accuracy']:.4f}")
        print(f"\nTexts without emoticons: {len(without_emoticons)} ({len(without_emoticons)/len(test_data['texts'])*100:.1f}%)")
        print(f"Accuracy: {results['without_emoticons']['accuracy']:.4f}")
        
        improvement = results['with_emoticons']['accuracy'] - results['without_emoticons']['accuracy']
        print(f"\n🎯 Performance gain from emoticons: {improvement:.4f} ({improvement*100:.2f}%)")
        
        return results
    
    def _evaluate_subset(self, data, indices):
        """Evaluate model on a subset of data"""
        subset_texts = [data['texts'][i] for i in indices]
        subset_labels = [data['labels'][i] for i in indices]
        
        predictions = self._get_predictions(subset_texts)
        
        return {
            'accuracy': accuracy_score(subset_labels, predictions),
            'precision_recall_f1': precision_recall_fscore_support(subset_labels, predictions, average='weighted'),
            'predictions': predictions,
            'true_labels': subset_labels
        }
    
    def analyze_vader_correlation(self, texts, true_labels):
        """Analyze correlation between VADER scores and model predictions"""
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        analyzer = SentimentIntensityAnalyzer()
        
        vader_predictions = []
        vader_scores = []
        
        for text in texts:
            scores = analyzer.polarity_scores(text)
            vader_scores.append(scores['compound'])
            
            # Convert VADER score to class
            if scores['compound'] >= 0.05:
                vader_predictions.append(2)  # Positive
            elif scores['compound'] <= -0.05:
                vader_predictions.append(0)  # Negative
            else:
                vader_predictions.append(1)  # Neutral
        
        # Get model predictions
        model_predictions = self._get_predictions(texts)
        
        # Calculate metrics
        vader_accuracy = accuracy_score(true_labels, vader_predictions)
        model_accuracy = accuracy_score(true_labels, model_predictions)
        
        # Correlation between VADER and model
        correlation, p_value = pearsonr(vader_predictions, model_predictions)
        
        print("\n📈 VADER vs MODEL COMPARISON")
        print("=" * 50)
        print(f"VADER Accuracy: {vader_accuracy:.4f}")
        print(f"Model Accuracy: {model_accuracy:.4f}")
        print(f"Improvement over VADER: {model_accuracy - vader_accuracy:.4f} ({(model_accuracy - vader_accuracy)*100:.2f}%)")
        print(f"Correlation: {correlation:.4f} (p-value: {p_value:.4f})")
        
        return {
            'vader_accuracy': vader_accuracy,
            'model_accuracy': model_accuracy,
            'correlation': correlation,
            'improvement': model_accuracy - vader_accuracy
        }