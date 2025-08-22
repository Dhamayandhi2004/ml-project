# main.py
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Import your modules
from src.preprocess import load_data, preprocess
from src.feature_engineering import MultiViewFeatureExtractor
from src.emoji_bilstm_cnn_model import E_BiLSTM_CNN, EmojiSentimentTrainer

# Initialize VADER analyzer
analyzer = SentimentIntensityAnalyzer()

# Custom Dataset for E_BiLSTM_CNN
class SentimentDataset(Dataset):
    def __init__(self, text_features, labels):
        self.text_features = text_features
        self.labels = labels
        # Create dummy emoji inputs since model expects them
        self.emoji_features = torch.zeros((len(labels), 10), dtype=torch.long)
        
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return (
            self.text_features[idx],
            self.emoji_features[idx],
            None,  # emoji_positions
            self.labels[idx]
        )

def main():
    # Set random seeds
    torch.manual_seed(42)
    np.random.seed(42)
    
    print("Loading and preprocessing data...")
    # Load data
    df = load_data("data/training.1600000.processed.noemoticon.csv")
    df = preprocess(df)
    
    # Sample for faster training
    df = df.sample(n=50000, random_state=42)
    
    # Prepare features
    texts = df['text_clean'].values
    labels = df['sentiment'].values
    
    print("Extracting features...")
    # Feature extraction
    feature_extractor = MultiViewFeatureExtractor(max_len=100, max_features=10000)
    vader_features = df[['compound', 'positive', 'negative', 'neutral']].values
    features = feature_extractor.fit_transform(texts, vader_features)
    
    # Create dataset
    dataset = SentimentDataset(
        features['text'],
        torch.tensor(labels, dtype=torch.long)
    )
    
    # Split dataset
    train_size = int(0.8 * len(dataset))
    val_size = int(0.1 * len(dataset))
    test_size = len(dataset) - train_size - val_size
    
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size]
    )
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    print("Initializing model...")
    # Initialize model
    vocab_size = len(feature_extractor.word_to_idx)
    model = E_BiLSTM_CNN(
        vocab_size=vocab_size,
        embedding_dim=200,
        lstm_hidden_dim=128,
        num_filters=100,
        filter_sizes=[3, 4, 5],
        emoji_vocab_size=100,
        emoji_embedding_dim=50,
        num_classes=3,
        dropout_rate=0.5,
        use_attention=True,
        use_multiview_fusion=False  # Simplified
            )
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Initialize trainer
    trainer = EmojiSentimentTrainer(model)
    
    print("\nStarting training...")
    # Training loop
    best_val_acc = 0
    for epoch in range(10):  # 10 epochs
        train_loss, train_acc = trainer.train_epoch(train_loader, epoch)
        val_loss, val_acc = trainer.validate(val_loader)
        
        print(f"\nEpoch {epoch+1}/10")
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'best_model.pth')
            print(f"Saved best model with validation accuracy: {val_acc:.2f}%")
    
    # Load best model
    model.load_state_dict(torch.load('best_model.pth'))
    
    print("\nEvaluating on test set...")
    # Test evaluation
    model.eval()
    test_predictions = []
    test_labels = []
    
    with torch.no_grad():
        for text_input, emoji_input, emoji_pos, labels in test_loader:
            text_input = text_input.to(trainer.device)
            emoji_input = emoji_input.to(trainer.device)
            labels = labels.to(trainer.device)
            
            outputs, _ = model(text_input, emoji_input)
            predictions = outputs.argmax(dim=1)
            
            test_predictions.extend(predictions.cpu().numpy())
            test_labels.extend(labels.cpu().numpy())
    
    # Calculate metrics
    test_accuracy = np.mean(np.array(test_predictions) == np.array(test_labels))
    print(f"\nTest Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(test_labels, test_predictions, 
                              target_names=['Negative', 'Neutral', 'Positive']))
    
    # Confusion matrix
    cm = confusion_matrix(test_labels, test_predictions)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Negative', 'Neutral', 'Positive'],
                yticklabels=['Negative', 'Neutral', 'Positive'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('confusion_matrix.png')
    plt.show()
    
    # Save results
    results = {
        'test_accuracy': float(test_accuracy),
        'best_val_accuracy': float(best_val_acc / 100),
        'confusion_matrix': cm.tolist()
    }
    
    import json
    with open('results.json', 'w') as f:
        json.dump(results, f, indent=4)
    
    print("\n" + "="*50)
    print("EMOTICON IMPACT ANALYSIS")
    print("="*50)
    
    # Test emoticon impact with VADER
    test_samples = [
        "I love this movie :)",
        "I love this movie",
        "This is terrible :(",
        "This is terrible",
        "It's okay :|",
        "It's okay"
    ]
    
    model.eval()
    for i in range(0, len(test_samples), 2):
        with_emoticon = test_samples[i]
        without_emoticon = test_samples[i+1]
        
                # Get VADER scores
        vader_with = analyzer.polarity_scores(with_emoticon)
        vader_without = analyzer.polarity_scores(without_emoticon)
        
        # Process texts
        features_with = feature_extractor.transform([with_emoticon], 
                                                   np.array([[vader_with['compound'], 
                                                             vader_with['pos'],
                                                             vader_with['neg'], 
                                                             vader_with['neu']]]))
        features_without = feature_extractor.transform([without_emoticon], 
                                                      np.array([[vader_without['compound'], 
                                                                vader_without['pos'],
                                                                vader_without['neg'], 
                                                                vader_without['neu']]]))
        
        # Create dummy emoji inputs
        dummy_emoji = torch.zeros((1, 10), dtype=torch.long)
        
        with torch.no_grad():
            # Predict with emoticon
            output_with, _ = model(features_with['text'].to(trainer.device), 
                                  dummy_emoji.to(trainer.device))
            pred_with = output_with.argmax(dim=1).item()
            conf_with = torch.softmax(output_with, dim=1).max().item()
            
            # Predict without emoticon
            output_without, _ = model(features_without['text'].to(trainer.device), 
                                     dummy_emoji.to(trainer.device))
            pred_without = output_without.argmax(dim=1).item()
            conf_without = torch.softmax(output_without, dim=1).max().item()
        
        print(f"\nText: '{with_emoticon}'")
        print(f"  Prediction: {['Negative', 'Neutral', 'Positive'][pred_with]} (confidence: {conf_with:.3f})")
        print(f"  VADER score: {vader_with['compound']:.3f}")
        
        print(f"\nText: '{without_emoticon}'")
        print(f"  Prediction: {['Negative', 'Neutral', 'Positive'][pred_without]} (confidence: {conf_without:.3f})")
        print(f"  VADER score: {vader_without['compound']:.3f}")
        
        print(f"\nImpact: VADER difference = {abs(vader_with['compound'] - vader_without['compound']):.3f}")
        print("-" * 40)
    
    # Plot training history
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(trainer.train_losses, label='Train Loss')
    plt.plot(trainer.val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(trainer.train_accuracies, label='Train Accuracy')
    plt.plot(trainer.val_accuracies, label='Val Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('Training and Validation Accuracy')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.show()
    
    print("\n" + "="*50)
    print("FINAL RESULTS SUMMARY")
    print("="*50)
    print(f"Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"Test Accuracy: {test_accuracy*100:.2f}%")
    print(f"\nModel successfully trained and evaluated!")
    print(f"Check 'confusion_matrix.png' and 'training_history.png' for visualizations")
    print(f"Results saved to 'results.json'")

if __name__ == "__main__":
    main()