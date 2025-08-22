import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
import re
from collections import defaultdict

class EmojiAwareAttention(nn.Module):
    """
    Attention mechanism for emoji-text interaction
    """
    def __init__(self, hidden_dim: int, emoji_dim: int):
        super(EmojiAwareAttention, self).__init__()
        self.hidden_dim = hidden_dim
        self.emoji_dim = emoji_dim
        
        # Attention weights for text-emoji interaction
        self.W_text = nn.Linear(hidden_dim, hidden_dim)
        self.W_emoji = nn.Linear(emoji_dim, hidden_dim)
        self.W_attention = nn.Linear(hidden_dim, 1)
        
        # Context vector for attention
        self.context_vector = nn.Parameter(torch.randn(hidden_dim))
        
    def forward(self, text_features: torch.Tensor, emoji_features: torch.Tensor):
        """
        Args:
            text_features: [batch_size, seq_len, hidden_dim]
            emoji_features: [batch_size, num_emojis, emoji_dim]
        Returns:
            attended_features: [batch_size, hidden_dim]
            attention_weights: [batch_size, seq_len]
        """
        batch_size, seq_len, _ = text_features.shape
        
        # Project text features
        text_proj = self.W_text(text_features)  # [batch_size, seq_len, hidden_dim]
        
        # Project and expand emoji features
        emoji_proj = self.W_emoji(emoji_features)  # [batch_size, num_emojis, hidden_dim]
        emoji_context = emoji_proj.mean(dim=1, keepdim=True)  # [batch_size, 1, hidden_dim]
        
        # Compute attention scores
        combined = torch.tanh(text_proj + emoji_context)  # [batch_size, seq_len, hidden_dim]
        attention_scores = self.W_attention(combined).squeeze(-1)  # [batch_size, seq_len]
        
        # Apply softmax to get attention weights
        attention_weights = F.softmax(attention_scores, dim=1)  # [batch_size, seq_len]
        
        # Apply attention to text features
        attended_features = torch.bmm(
            attention_weights.unsqueeze(1), 
            text_features
        ).squeeze(1)  # [batch_size, hidden_dim]
        
        return attended_features, attention_weights

class MultiViewFusion(nn.Module):
    """
    Separate views for text and emoji features with sophisticated fusion
    """
    def __init__(
        self,
        text_feature_dim: int,
        emoji_feature_dim: int,
        fusion_dim: int = 256
    ):
        super(MultiViewFusion, self).__init__()
        
        # Text view processing
        self.text_view = nn.Sequential(
            nn.Linear(text_feature_dim, fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(fusion_dim, fusion_dim // 2)
        )
        
        # Emoji view processing
        self.emoji_view = nn.Sequential(
            nn.Linear(emoji_feature_dim, fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(fusion_dim, fusion_dim // 2)
        )
        
        # Cross-modal attention
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=fusion_dim // 2,
            num_heads=8,
            batch_first=True
        )
        
        # Fusion mechanism
        self.fusion_gate = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.Sigmoid()
        )
        
        self.final_projection = nn.Linear(fusion_dim // 2, fusion_dim // 2)
        
    def forward(self, text_features: torch.Tensor, emoji_features: torch.Tensor):
        """
        Args:
            text_features: [batch_size, text_feature_dim]
            emoji_features: [batch_size, emoji_feature_dim]
        """
        # Process separate views
        text_view = self.text_view(text_features)  # [batch_size, fusion_dim // 2]
        emoji_view = self.emoji_view(emoji_features)  # [batch_size, fusion_dim // 2]
        
        # Add sequence dimension for attention
        text_seq = text_view.unsqueeze(1)  # [batch_size, 1, fusion_dim // 2]
        emoji_seq = emoji_view.unsqueeze(1)  # [batch_size, 1, fusion_dim // 2]
        
        # Cross-modal attention
        attended_text, _ = self.cross_attention(text_seq, emoji_seq, emoji_seq)
        attended_emoji, _ = self.cross_attention(emoji_seq, text_seq, text_seq)
        
        # Remove sequence dimension
        attended_text = attended_text.squeeze(1)
        attended_emoji = attended_emoji.squeeze(1)
        
        # Gated fusion
        combined = torch.cat([attended_text, attended_emoji], dim=1)
        gate = self.fusion_gate(combined)
        
        fused_features = gate * attended_text + (1 - gate) * attended_emoji
        
        return self.final_projection(fused_features)

class E_BiLSTM_CNN(nn.Module):
    """
    Enhanced BiLSTM-CNN model with emoji-aware sentiment analysis
    """
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 300,
        lstm_hidden_dim: int = 128,
        num_filters: int = 100,
        filter_sizes: List[int] = [3, 4, 5],
        emoji_vocab_size: int = 1000,
        emoji_embedding_dim: int = 50,
        num_classes: int = 3,
        dropout_rate: float = 0.5,
        use_attention: bool = True,
        use_multiview_fusion: bool = True
    ):
        super(E_BiLSTM_CNN, self).__init__()
        
        self.use_attention = use_attention
        self.use_multiview_fusion = use_multiview_fusion
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # ✅ Fixed
        
        # Text embedding layer
        self.text_embedding = nn.Embedding(vocab_size, embedding_dim)
        
        # Emoji embedding layer
        self.emoji_embedding = nn.Embedding(emoji_vocab_size, emoji_embedding_dim)
        
        # BiLSTM for text processing
        self.bilstm = nn.LSTM(
            embedding_dim,
            lstm_hidden_dim,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=dropout_rate if dropout_rate > 0 else 0
        )
        
        # CNN layers with different filter sizes
        self.convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=2 * lstm_hidden_dim,  # bidirectional
                out_channels=num_filters,
                kernel_size=fs,
                padding=fs//2  # ✅ Fixed padding
            )
            for fs in filter_sizes
        ])
        
        # Batch normalization for CNN
        self.conv_bns = nn.ModuleList([
            nn.BatchNorm1d(num_filters) for _ in filter_sizes
        ])
        
        # Emoji feature processing
        self.emoji_processor = nn.Sequential(
            nn.Linear(emoji_embedding_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 64)
        )
        
        # Emoji positional encoding
        self.emoji_position_encoding = nn.Embedding(512, emoji_embedding_dim)
        
        # ✅ FIXED: Add dropout layer
        self.dropout = nn.Dropout(dropout_rate)
        
        # Attention mechanism
        if use_attention:
            self.attention = EmojiAwareAttention(
                hidden_dim=2 * lstm_hidden_dim,
                emoji_dim=64
            )
        
        # ✅ FIXED: Calculate feature dimensions properly
        cnn_output_dim = len(filter_sizes) * num_filters * 2  # *2 for max+avg pooling
        
        if not use_multiview_fusion:
            # Traditional fusion layer for simple concatenation
            concat_dim = cnn_output_dim + 64  # CNN + emoji features
            if use_attention:
                concat_dim += 2 * lstm_hidden_dim  # Add attention features
                
            self.fusion_layer = nn.Sequential(
                nn.Linear(concat_dim, 256),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            )
            final_dim = 128
        else:
            # Will use MultiViewFusion
            final_dim = 128  # MultiViewFusion output dimension
            
        # ✅ FIXED: Add classifier layer
        self.classifier = nn.Linear(final_dim, num_classes)
        
        # Initialize fusion module placeholder
        self.fusion = None

    def forward(
        self, 
        text_input: torch.Tensor, 
        emoji_input: torch.Tensor,
        emoji_positions: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass with comprehensive feature extraction
        """
        batch_size = text_input.size(0)
        attention_info = {}
        
        # Text processing with embeddings
        text_embedded = self.text_embedding(text_input)
        text_embedded = self.dropout(text_embedded)  # ✅ Now works
        
        # BiLSTM processing
        lstm_out, (hidden, cell) = self.bilstm(text_embedded)
        lstm_out = self.dropout(lstm_out)
        
        # CNN processing with multiple filters
        lstm_out_transposed = lstm_out.transpose(1, 2)
        conv_outputs = []
        
        for i, (conv, bn) in enumerate(zip(self.convs, self.conv_bns)):
            conv_out = conv(lstm_out_transposed)
            conv_out = bn(conv_out)
            conv_out = F.relu(conv_out)
            
            # Global max pooling and average pooling
            max_pooled = F.adaptive_max_pool1d(conv_out, 1).squeeze(2)
            avg_pooled = F.adaptive_avg_pool1d(conv_out, 1).squeeze(2)
            
            # Combine both pooling methods
            combined_pooled = torch.cat([max_pooled, avg_pooled], dim=1)
            conv_outputs.append(combined_pooled)
        
        # Concatenate all CNN features
        cnn_features = torch.cat(conv_outputs, dim=1)
        
        # Emoji processing with positional encoding
        emoji_embedded = self.emoji_embedding(emoji_input)
        
        if emoji_positions is not None:
            # ✅ Fixed: Clamp positions to valid range
            emoji_positions = torch.clamp(emoji_positions, 0, 511)
            pos_encoding = self.emoji_position_encoding(emoji_positions)
            emoji_embedded = emoji_embedded + pos_encoding
        
        emoji_features = self.emoji_processor(emoji_embedded)
        emoji_aggregated = emoji_features.mean(dim=1)
        
        # Apply attention mechanism
        attended_features = None
        if self.use_attention:
            attended_features, attention_weights = self.attention(lstm_out, emoji_features)
            if return_attention:
                attention_info['attention_weights'] = attention_weights
                attention_info['text_attention'] = attended_features
        
        # Feature fusion
        if self.use_multiview_fusion:
            # Prepare text features for fusion
            text_features_for_fusion = cnn_features
            if self.use_attention and attended_features is not None:
                text_features_for_fusion = torch.cat([cnn_features, attended_features], dim=1)
            
            # Initialize fusion module if needed
            if self.fusion is None:
                self.fusion = MultiViewFusion(
                    text_feature_dim=text_features_for_fusion.size(1),
                    emoji_feature_dim=emoji_aggregated.size(1)
                ).to(self.device)
            
            fused_features = self.fusion(text_features_for_fusion, emoji_aggregated)
        else:
            # Simple concatenation
            features_to_concat = [cnn_features, emoji_aggregated]
            if self.use_attention and attended_features is not None:
                features_to_concat.append(attended_features)
            
            concatenated_features = torch.cat(features_to_concat, dim=1)
            fused_features = self.fusion_layer(concatenated_features)  # ✅ Now works
        
        # Store features for analysis
        attention_info['final_features'] = fused_features
        
        # Classification
        output = self.classifier(fused_features)  # ✅ Now works
        
        return output, attention_info

# Rest of your classes (EmojiSentimentTrainer, ExplainabilityAnalyzer) remain the same...

class EmojiSentimentTrainer:
    """
    Complete training pipeline with advanced features
    """
    def __init__(
        self,
        model: E_BiLSTM_CNN,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        self.model = model.to(device)
        self.device = device
        
        # Loss function with class weighting
        self.criterion = nn.CrossEntropyLoss()
        
        # Optimizer with different learning rates for different components
        self.optimizer = self._create_optimizer()
        
        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max', factor=0.5, patience=3, verbose=True
        )
        
        # Training metrics
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        
    def _create_optimizer(self):
        """Create optimizer with different learning rates"""
        embedding_params = list(self.model.text_embedding.parameters()) + \
                          list(self.model.emoji_embedding.parameters())
        
        lstm_params = list(self.model.bilstm.parameters())
        
        cnn_params = []
        for conv, bn in zip(self.model.convs, self.model.conv_bns):
            cnn_params.extend(list(conv.parameters()) + list(bn.parameters()))
        
        other_params = []
        for name, param in self.model.named_parameters():
            if not any(param is p for p in embedding_params + lstm_params + cnn_params):
                other_params.append(param)
        
        return torch.optim.AdamW([
            {'params': embedding_params, 'lr': 1e-5},  # Lower LR for embeddings
            {'params': lstm_params, 'lr': 3e-4},
            {'params': cnn_params, 'lr': 5e-4},
            {'params': other_params, 'lr': 1e-3}
        ], weight_decay=1e-4)
    
    def train_epoch(self, train_loader, epoch: int):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, (text_input, emoji_input, emoji_pos, labels) in enumerate(train_loader):
            text_input = text_input.to(self.device)
            emoji_input = emoji_input.to(self.device)
            emoji_pos = emoji_pos.to(self.device) if emoji_pos is not None else None
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs, attention_info = self.model(text_input, emoji_input, emoji_pos)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            if batch_idx % 100 == 0:
                print(f'Epoch: {epoch}, Batch: {batch_idx}, Loss: {loss.item():.4f}, '
                      f'Acc: {100.*correct/total:.2f}%')
        
        epoch_loss = total_loss / len(train_loader)
        epoch_acc = 100. * correct / total
        
        self.train_losses.append(epoch_loss)
        self.train_accuracies.append(epoch_acc)
        
        return epoch_loss, epoch_acc
    
    def validate(self, val_loader):
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for text_input, emoji_input, emoji_pos, labels in val_loader:
                text_input = text_input.to(self.device)
                emoji_input = emoji_input.to(self.device)
                emoji_pos = emoji_pos.to(self.device) if emoji_pos is not None else None
                labels = labels.to(self.device)
                
                outputs, _ = self.model(text_input, emoji_input, emoji_pos)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        val_loss = total_loss / len(val_loader)
        val_acc = 100. * correct / total
        
        self.val_losses.append(val_loss)
        self.val_accuracies.append(val_acc)
        
        return val_loss, val_acc

class ExplainabilityAnalyzer:
    """
    Comprehensive explainability and visualization tools
    """
    def __init__(self, model: E_BiLSTM_CNN, tokenizer, emoji_tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.emoji_tokenizer = emoji_tokenizer
        
    def analyze_attention(
        self, 
        text: str, 
        emojis: List[str], 
        true_label: Optional[int] = None
    ) -> Dict:
        """
        Analyze attention patterns for explainability
        """
        self.model.eval()
        
        # Tokenize input
        text_tokens = self.tokenizer.encode(text)
        emoji_tokens = [self.emoji_tokenizer.get(emoji, 0) for emoji in emojis]
        
        # Convert to tensors
        text_input = torch.tensor([text_tokens])
        emoji_input = torch.tensor([emoji_tokens + [0] * (10 - len(emoji_tokens))])  # Pad to 10
        
        with torch.no_grad():
            outputs, attention_info = self.model(
                text_input, emoji_input, return_attention=True
            )
            
        # Get predictions
        probabilities = F.softmax(outputs, dim=1)
        predicted_class = outputs.argmax(1).item()
        
        # Extract attention weights
        attention_weights = attention_info.get('attention_weights', None)
        
        # Prepare results
        results = {
            'text': text,
            'emojis': emojis,
            'predicted_class': predicted_class,
            'probabilities': probabilities.cpu().numpy()[0],
            'true_label': true_label,
            'tokens': self.tokenizer.decode(text_tokens).split(),
            'attention_weights': attention_weights.cpu().numpy()[0] if attention_weights is not None else None,
            'important_words': self._get_important_words(text_tokens, attention_weights)
        }
        
        return results
    
    def _get_important_words(self, tokens, attention_weights, top_k=5):
        """Extract most important words based on attention"""
        if attention_weights is None:
            return []
        
        # Get top-k attention weights
        top_indices = attention_weights[0].argsort()[-top_k:][::-1]
        
        important_words = []
        for idx in top_indices:
            if idx < len(tokens):
                word = self.tokenizer.decode([tokens[idx]])
                weight = attention_weights[0][idx].item()
                important_words.append((word, weight))
        
        return important_words
    
    def visualize_attention(self, analysis_result: Dict):
        """
        Create attention visualization (requires matplotlib)
        """
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            
            tokens = analysis_result['tokens']
            attention_weights = analysis_result['attention_weights']
            
            if attention_weights is None:
                print("No attention weights available for visualization")
                return
            
            # Create attention heatmap
            plt.figure(figsize=(12, 4))
            sns.heatmap(
                attention_weights.reshape(1, -1)[:, :len(tokens)],
                xticklabels=tokens,
                cmap='Blues',
                cbar=True
            )
            plt.title(f"Attention Weights - Predicted: {analysis_result['predicted_class']}")
            plt.xlabel("Tokens")
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.show()
            
        except ImportError:
            print("Matplotlib/Seaborn not available. Install for visualization.")
    
    def generate_explanation_report(self, analysis_result: Dict) -> str:
        """
        Generate human-readable explanation report
        """
        report = f"""
        📊 SENTIMENT ANALYSIS EXPLANATION REPORT
        ========================================
        
        📝 Text: "{analysis_result['text']}"
        😀 Emojis: {', '.join(analysis_result['emojis'])}
        
        🎯 Prediction: Class {analysis_result['predicted_class']}
        📈 Confidence: {analysis_result['probabilities'].max():.3f}
        
        🔍 Most Important Words:
        """
        
        for word, weight in analysis_result['important_words']:
            report += f"   • {word}: {weight:.3f}\n"
        
        report += f"""
        💭 Model Reasoning:
        The model focused most on the words listed above when making its prediction.
        Higher attention weights indicate stronger influence on the final decision.
        
        📊 Class Probabilities:
        """
        
        for i, prob in enumerate(analysis_result['probabilities']):
            report += f"   Class {i}: {prob:.3f} ({prob*100:.1f}%)\n"
        
        return report

# Example usage and testing
def create_sample_data():
    """Create sample data for testing"""
    texts = [
        "I love this movie! It's amazing 😍",
        "This is terrible 😞 I hate it",
        "It's okay, nothing special 😐",
        "Absolutely fantastic! Best ever! 🎉✨",
        "Not good at all 👎😠"
    ]
    
    labels = [2, 0, 1, 2, 0]  # 0: negative, 1: neutral, 2: positive
    
    return texts, labels

# Usage example
if __name__ == "__main__":
    # Initialize model
    model = E_BiLSTM_CNN(
        vocab_size=10000,
        embedding_dim=300,
        lstm_hidden_dim=128,
        num_filters=100,
        filter_sizes=[3, 4, 5],
        emoji_vocab_size=1000,
        emoji_embedding_dim=50,
        num_classes=3,
        dropout_rate=0.5,
        use_attention=True,
        use_multiview_fusion=True
    )
    
    print("✅ E-BiLSTM-CNN Model initialized successfully!")
    print(f"📊 Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"🧠 Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")