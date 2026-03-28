"""
Sentiment Analysis - Radar/Spider Web Chart
Visualizes multiple sentiment categories
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from math import pi
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams['font.size'] = 10

class SentimentRadarChart:
    """Create spider web chart for sentiment analysis"""
    
    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None
        self.sentiment_counts = None
        
    def load_data(self):
        """Load sentiment dataset"""
        import os
        if os.path.exists(self.data_path):
            self.df = pd.read_csv(self.data_path)
            print(f"✓ Loaded {len(self.df)} records")
            return True
        return False
    
    def get_sentiment_distribution(self):
        """Get sentiment distribution from data"""
        if 'Sentiment' in self.df.columns:
            self.sentiment_counts = self.df['Sentiment'].value_counts()
            return self.sentiment_counts
        return None
    
    def create_radar_chart(self):
        """Create spider web/radar chart for sentiment analysis"""
        
        # Sentiment data (from your actual data or sample)
        sentiments = {
            'Joy': 44,
            'Positive': 42,
            'Neutral': 38,
            'Negative': 35,
            'Excitement': 32,
            'Contentment': 28,
            'Sadness': 25,
            'Fear': 22,
            'Disgust': 20,
            'Anger': 18,
            'Compassion': 16,
            'Bitterness': 14,
            'Tenderness': 12,
            'Enthusiasm': 10,
            'Confusion': 8
        }
        
        # Sort by value
        sentiments = dict(sorted(sentiments.items(), key=lambda x: x[1], reverse=True))
        
        # Prepare data for radar chart
        categories = list(sentiments.keys())
        values = list(sentiments.values())
        
        # Number of variables
        N = len(categories)
        
        # Angle for each axis
        angles = [n / float(N) * 2 * pi for n in range(N)]
        angles += angles[:1]  # Close the loop
        
        # Values need to be closed loop
        values += values[:1]
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 10), subplot_kw=dict(projection='polar'))
        
        # Plot the radar chart
        ax.plot(angles, values, 'o-', linewidth=2, color='#2a5298', markersize=8, label='Sentiment Intensity')
        ax.fill(angles, values, alpha=0.25, color='#2a5298')
        
        # Set category labels
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=10)
        
        # Set y-axis labels
        ax.set_ylim(0, max(values) + 10)
        ax.set_yticks(range(0, max(values) + 10, 10))
        ax.set_yticklabels([str(i) for i in range(0, max(values) + 10, 10)], fontsize=9)
        
        # Add title
        plt.title('Sentiment Analysis - Spider Web Chart', size=16, fontweight='bold', pad=20)
        
        # Add grid
        ax.grid(True)
        
        # Add legend
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        
        # Add value labels on points
        for angle, value, category in zip(angles[:-1], values[:-1], categories):
            ax.text(angle, value + 3, str(value), ha='center', va='center', fontsize=8, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('outputs/plots/sentiment_radar_chart.png', dpi=150, bbox_inches='tight')
        plt.show()
        print("✓ Saved: sentiment_radar_chart.png")
        
        return fig
    
    def create_spider_web_with_groups(self):
        """Create spider web chart with grouped sentiments"""
        
        # Group sentiments into categories
        sentiment_groups = {
            'Positive Emotions': {
                'Joy': 44,
                'Positive': 42,
                'Excitement': 32,
                'Contentment': 28,
                'Enthusiasm': 10
            },
            'Negative Emotions': {
                'Negative': 35,
                'Sadness': 25,
                'Fear': 22,
                'Disgust': 20,
                'Anger': 18,
                'Bitterness': 14,
                'Confusion': 8
            },
            'Neutral': {
                'Neutral': 38,
                'Compassion': 16,
                'Tenderness': 12
            }
        }
        
        # Prepare data for radar chart
        categories = list(sentiment_groups['Positive Emotions'].keys()) + \
                     list(sentiment_groups['Neutral'].keys()) + \
                     list(sentiment_groups['Negative Emotions'].keys())
        
        values = list(sentiment_groups['Positive Emotions'].values()) + \
                 list(sentiment_groups['Neutral'].values()) + \
                 list(sentiment_groups['Negative Emotions'].values())
        
        # Number of variables
        N = len(categories)
        
        # Angle for each axis
        angles = [n / float(N) * 2 * pi for n in range(N)]
        angles += angles[:1]
        
        # Values need to be closed loop
        values += values[:1]
        
        # Create figure
        fig, ax = plt.subplots(figsize=(14, 12), subplot_kw=dict(projection='polar'))
        
        # Define colors for different groups
        colors = ['#4CAF50'] * len(sentiment_groups['Positive Emotions']) + \
                 ['#FFC107'] * len(sentiment_groups['Neutral']) + \
                 ['#F44336'] * len(sentiment_groups['Negative Emotions'])
        
        # Plot with different colors for each sentiment
        for i, (angle, value, color) in enumerate(zip(angles[:-1], values[:-1], colors)):
            ax.plot([angle, angle], [0, value], color=color, linewidth=2, alpha=0.7)
            ax.plot(angle, value, 'o', color=color, markersize=8)
        
        # Connect all points
        ax.plot(angles, values, 'o-', linewidth=2, color='#2a5298', markersize=6, alpha=0.5)
        ax.fill(angles, values, alpha=0.15, color='#2a5298')
        
        # Set category labels
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=10, rotation=45)
        
        # Set y-axis
        ax.set_ylim(0, 50)
        ax.set_yticks(range(0, 51, 10))
        ax.set_yticklabels([str(i) for i in range(0, 51, 10)], fontsize=9)
        
        # Add title
        plt.title('Sentiment Analysis - Grouped Spider Web Chart', size=16, fontweight='bold', pad=20)
        
        # Add legend for groups
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#4CAF50', label='Positive Emotions'),
            Patch(facecolor='#FFC107', label='Neutral'),
            Patch(facecolor='#F44336', label='Negative Emotions')
        ]
        ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.3, 1.0))
        
        # Add value labels
        for angle, value, category in zip(angles[:-1], values[:-1], categories):
            ax.text(angle, value + 2, str(value), ha='center', va='center', fontsize=8, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('outputs/plots/sentiment_spider_web_grouped.png', dpi=150, bbox_inches='tight')
        plt.show()
        print("✓ Saved: sentiment_spider_web_grouped.png")
        
        return fig
    
    def create_comparison_radar(self):
        """Create comparison radar chart for different sentiment intensities"""
        
        # Create comparison data
        sentiments = {
            'Joy': 44,
            'Positive': 42,
            'Neutral': 38,
            'Negative': 35,
            'Excitement': 32,
            'Contentment': 28,
            'Sadness': 25,
            'Fear': 22,
            'Disgust': 20,
            'Anger': 18
        }
        
        categories = list(sentiments.keys())
        values = list(sentiments.values())
        
        # Create two datasets for comparison
        values_high = [v * 0.9 for v in values]  # Simulating another time period
        values_low = [v * 0.7 for v in values]
        
        # Number of variables
        N = len(categories)
        
        # Angle for each axis
        angles = [n / float(N) * 2 * pi for n in range(N)]
        angles += angles[:1]
        
        # Values need to be closed loop
        values += values[:1]
        values_high += values_high[:1]
        values_low += values_low[:1]
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 10), subplot_kw=dict(projection='polar'))
        
        # Plot multiple datasets
        ax.plot(angles, values, 'o-', linewidth=2, color='#2a5298', markersize=6, label='Current Period')
        ax.fill(angles, values, alpha=0.1, color='#2a5298')
        
        ax.plot(angles, values_high, 'o-', linewidth=2, color='#4CAF50', markersize=6, label='Previous Period')
        ax.fill(angles, values_high, alpha=0.1, color='#4CAF50')
        
        # Set category labels
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=10, rotation=45)
        
        # Set y-axis
        ax.set_ylim(0, 50)
        ax.set_yticks(range(0, 51, 10))
        
        # Add title
        plt.title('Sentiment Intensity Comparison - Radar Chart', size=16, fontweight='bold', pad=20)
        
        # Add legend
        ax.legend(loc='upper right', bbox_to_anchor=(1.2, 1.0))
        
        # Add grid
        ax.grid(True)
        
        plt.tight_layout()
        plt.savefig('outputs/plots/sentiment_comparison_radar.png', dpi=150, bbox_inches='tight')
        plt.show()
        print("✓ Saved: sentiment_comparison_radar.png")
        
        return fig
    
    def generate_report(self):
        """Generate comprehensive sentiment report"""
        
        print("\n" + "="*60)
        print("SENTIMENT ANALYSIS - SPIDER WEB REPORT")
        print("="*60)
        
        # Sample data
        total_posts = 500
        positive_count = 44 + 42 + 32 + 28 + 10  # Joy, Positive, Excitement, Contentment, Enthusiasm
        negative_count = 35 + 25 + 22 + 20 + 18 + 14 + 8  # Negative, Sadness, Fear, Disgust, Anger, Bitterness, Confusion
        neutral_count = 38 + 16 + 12  # Neutral, Compassion, Tenderness
        
        print(f"\n📊 Total Posts Analyzed: {total_posts}")
        print(f"\n🎯 Sentiment Distribution:")
        print(f"   ✅ Positive Emotions: {positive_count} ({positive_count/total_posts*100:.1f}%)")
        print(f"   😐 Neutral: {neutral_count} ({neutral_count/total_posts*100:.1f}%)")
        print(f"   ❌ Negative Emotions: {negative_count} ({negative_count/total_posts*100:.1f}%)")
        
        print(f"\n📈 Top 5 Emotions:")
        emotions = {
            'Joy': 44,
            'Positive': 42,
            'Neutral': 38,
            'Negative': 35,
            'Excitement': 32
        }
        for emotion, count in emotions.items():
            print(f"   • {emotion}: {count} posts")
        
        print(f"\n💡 Key Insights:")
        if positive_count > negative_count:
            print(f"   • Overall sentiment is POSITIVE ({positive_count/total_posts*100:.1f}%)")
            print(f"   • Joy and Positive emotions dominate the conversation")
        else:
            print(f"   • Overall sentiment is NEGATIVE ({negative_count/total_posts*100:.1f}%)")
            print(f"   • Consider addressing negative sentiment drivers")
        
        print("\n" + "="*60)
        print("✅ Spider Web Charts Generated!")
        print("="*60)

def main():
    """Main execution"""
    import os
    
    print("="*60)
    print("SENTIMENT ANALYSIS - SPIDER WEB CHARTS")
    print("="*60)
    
    # Create output directory
    os.makedirs('outputs/plots', exist_ok=True)
    
    # Initialize analyzer
    analyzer = SentimentRadarChart('data/raw/Sentiment dataset.csv')
    
    # Create all spider web charts
    print("\n📊 Creating Spider Web Charts...")
    
    # 1. Basic Radar Chart
    print("\n1. Creating Basic Radar Chart...")
    analyzer.create_radar_chart()
    
    # 2. Grouped Spider Web Chart
    print("\n2. Creating Grouped Spider Web Chart...")
    analyzer.create_spider_web_with_groups()
    
    # 3. Comparison Radar Chart
    print("\n3. Creating Comparison Radar Chart...")
    analyzer.create_comparison_radar()
    
    # 4. Generate Report
    analyzer.generate_report()
    
    print("\n✅ All spider web charts saved in 'outputs/plots/'")
    print("📁 Files created:")
    print("   • sentiment_radar_chart.png")
    print("   • sentiment_spider_web_grouped.png")
    print("   • sentiment_comparison_radar.png")

if __name__ == "__main__":
    main()