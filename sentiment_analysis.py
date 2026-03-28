"""
NLP Sentiment Analysis - Level 3 Task 3
Complete sentiment analysis with visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import re
import warnings
warnings.filterwarnings('ignore')

# Download NLTK data
print("Downloading NLTK data...")
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
except:
    pass

class SentimentAnalyzer:
    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None
        
    def load_data(self):
        """Load sentiment dataset"""
        self.df = pd.read_csv(self.data_path)
        print(f"✓ Loaded {len(self.df)} records")
        return self.df
    
    def analyze_sentiment(self):
        """Analyze sentiment distribution"""
        if 'Sentiment' in self.df.columns:
            sentiment_counts = self.df['Sentiment'].value_counts()
            print("\n📊 Sentiment Distribution:")
            for sentiment, count in sentiment_counts.items():
                pct = (count / len(self.df)) * 100
                print(f"   {sentiment}: {count} ({pct:.1f}%)")
            return sentiment_counts
        return None
    
    def create_visualizations(self):
        """Create all visualizations"""
        os.makedirs('outputs/plots', exist_ok=True)
        
        # 1. Sentiment Distribution Pie Chart
        if 'Sentiment' in self.df.columns:
            sentiment_counts = self.df['Sentiment'].value_counts()
            
            plt.figure(figsize=(12, 5))
            
            # Pie Chart
            plt.subplot(1, 2, 1)
            colors = ['#4CAF50', '#FFC107', '#F44336', '#9E9E9E']
            plt.pie(sentiment_counts.values, labels=sentiment_counts.index, 
                    autopct='%1.1f%%', colors=colors[:len(sentiment_counts)])
            plt.title('Sentiment Distribution', fontsize=14, fontweight='bold')
            
            # Bar Chart
            plt.subplot(1, 2, 2)
            bars = plt.bar(sentiment_counts.index, sentiment_counts.values, 
                          color=colors[:len(sentiment_counts)])
            plt.title('Sentiment Counts', fontsize=14, fontweight='bold')
            plt.xlabel('Sentiment')
            plt.ylabel('Number of Posts')
            
            for bar in bars:
                height = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2., height,
                        f'{int(height)}', ha='center', va='bottom')
            
            plt.tight_layout()
            plt.savefig('outputs/plots/sentiment_analysis.png', dpi=100, bbox_inches='tight')
            plt.show()
            print("✓ Saved: sentiment_analysis.png")
        
        # 2. Word Cloud for Positive Sentiment
        if 'Text' in self.df.columns and 'Sentiment' in self.df.columns:
            positive_texts = self.df[self.df['Sentiment'] == 'Positive']['Text'].dropna()
            if len(positive_texts) > 0:
                all_positive = ' '.join(positive_texts.astype(str))
                all_positive = re.sub(r'[^a-zA-Z\s]', '', all_positive.lower())
                
                plt.figure(figsize=(10, 8))
                wordcloud = WordCloud(width=800, height=400, 
                                     background_color='white',
                                     colormap='Greens',
                                     max_words=100).generate(all_positive)
                plt.imshow(wordcloud, interpolation='bilinear')
                plt.axis('off')
                plt.title('Positive Sentiment - Word Cloud', fontsize=14, fontweight='bold')
                plt.savefig('outputs/plots/wordcloud_positive.png', dpi=100, bbox_inches='tight')
                plt.show()
                print("✓ Saved: wordcloud_positive.png")
            
            # 3. Word Cloud for Negative Sentiment
            negative_texts = self.df[self.df['Sentiment'] == 'Negative']['Text'].dropna()
            if len(negative_texts) > 0:
                all_negative = ' '.join(negative_texts.astype(str))
                all_negative = re.sub(r'[^a-zA-Z\s]', '', all_negative.lower())
                
                plt.figure(figsize=(10, 8))
                wordcloud = WordCloud(width=800, height=400, 
                                     background_color='white',
                                     colormap='Reds',
                                     max_words=100).generate(all_negative)
                plt.imshow(wordcloud, interpolation='bilinear')
                plt.axis('off')
                plt.title('Negative Sentiment - Word Cloud', fontsize=14, fontweight='bold')
                plt.savefig('outputs/plots/wordcloud_negative.png', dpi=100, bbox_inches='tight')
                plt.show()
                print("✓ Saved: wordcloud_negative.png")

if __name__ == "__main__":
    import os
    
    # Find the sentiment file
    sentiment_path = None
    possible_paths = [
        'data/raw/Sentiment dataset.csv',
        'data/Sentiment dataset.csv',
        'data/raw/3) Sentiment dataset.csv'
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            sentiment_path = path
            break
    
    if sentiment_path:
        print("="*60)
        print("NLP SENTIMENT ANALYSIS - Level 3 Task 3")
        print("="*60)
        
        analyzer = SentimentAnalyzer(sentiment_path)
        df = analyzer.load_data()
        analyzer.analyze_sentiment()
        analyzer.create_visualizations()
        
        print("\n✅ Sentiment Analysis Complete!")
        print("📁 Visualizations saved in outputs/plots/")
    else:
        print("❌ Sentiment dataset not found!")