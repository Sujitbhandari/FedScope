"""
FedScope: Quantifying FOMC Impact on Market Volatility
Analyzes event-driven volatility and regime shifts in financial markets.
"""

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# Try importing transformers for FinBERT
try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch
    FINBERT_AVAILABLE = True
except ImportError:
    FINBERT_AVAILABLE = False
    print("Warning: transformers library not available. Sentiment analysis will be disabled.")

# Configure plot styling
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 10


class MarketData:
    """Handles fetching and storing market data."""
    
    def __init__(self, start_date: str = "2020-01-01", end_date: str = None):
        """Set up the data fetcher with start and end dates."""
        self.start_date = start_date
        self.end_date = end_date or datetime.now().strftime("%Y-%m-%d")
        self.spy_data = None
        self.tnx_data = None
        
    def fetch_data(self, tickers: List[str] = ['SPY', '^TNX']) -> Dict[str, pd.DataFrame]:
        """Download OHLCV data for the given tickers from Yahoo Finance."""
        print(f"Fetching market data from {self.start_date} to {self.end_date}...")
        
        data_dict = {}
        for ticker in tickers:
            try:
                stock = yf.Ticker(ticker)
                df = stock.history(start=self.start_date, end=self.end_date)
                if df.empty:
                    print(f"Warning: No data retrieved for {ticker}")
                    continue
                data_dict[ticker] = df
                print(f"Retrieved {len(df)} days of data for {ticker}")
            except Exception as e:
                print(f"Error fetching {ticker}: {e}")
        
        # Store main dataframes
        if 'SPY' in data_dict:
            self.spy_data = data_dict['SPY']
        if '^TNX' in data_dict:
            self.tnx_data = data_dict['^TNX']
            
        return data_dict
    
    def get_spy_data(self) -> pd.DataFrame:
        """Return SPY data, fetching if needed."""
        if self.spy_data is None:
            self.fetch_data(['SPY'])
        return self.spy_data
    
    def get_tnx_data(self) -> pd.DataFrame:
        """Return TNX data, fetching if needed."""
        if self.tnx_data is None:
            self.fetch_data(['^TNX'])
        return self.tnx_data


class SentimentAnalyzer:
    """Processes FOMC statements to extract sentiment scores."""
    
    # FOMC statement text for meetings from 2022-2024
    FOMC_STATEMENTS = {
        "2022-03-16": "The Committee decided to raise the target range for the federal funds rate. Inflation remains elevated, reflecting supply and demand imbalances related to the pandemic. The invasion of Ukraine is causing tremendous human and economic hardship. The implications for the U.S. economy are highly uncertain.",
        "2022-05-04": "The Committee seeks to achieve maximum employment and inflation at the rate of 2 percent over the longer run. With appropriate firming in the stance of monetary policy, the Committee expects inflation to return to its 2 percent objective. The Committee is highly attentive to inflation risks.",
        "2022-06-15": "The Committee is strongly committed to returning inflation to its 2 percent objective. The labor market is extremely tight, and inflation is well above our longer-run goal. The Committee anticipates that ongoing increases in the target range will be appropriate.",
        "2022-07-27": "Recent indicators of spending and production have softened. Nonetheless, job gains have been robust in recent months, and the unemployment rate has remained low. Inflation remains elevated, reflecting supply and demand imbalances.",
        "2022-09-21": "The Committee is highly attentive to inflation risks. The Committee is strongly committed to returning inflation to its 2 percent objective. The Committee will continue to monitor the implications of incoming information for the economic outlook.",
        "2022-11-02": "The Committee anticipates that ongoing increases in the target range will be appropriate in order to attain a stance of monetary policy that is sufficiently restrictive to return inflation to 2 percent over time.",
        "2022-12-14": "The Committee will continue to monitor the implications of incoming information for the economic outlook. The Committee would be prepared to adjust the stance of monetary policy as appropriate if risks emerge.",
        "2023-02-01": "Inflation has eased somewhat but remains elevated. The Committee anticipates that ongoing increases in the target range will be appropriate. The Committee will continue to assess additional information and its implications for monetary policy.",
        "2023-03-22": "The U.S. banking system is sound and resilient. Recent developments are likely to result in tighter credit conditions for households and businesses and to weigh on economic activity, hiring, and inflation. The extent of these effects is uncertain.",
        "2023-05-03": "The Committee will continue to monitor the implications of incoming information for the economic outlook. The Committee would be prepared to adjust the stance of monetary policy as appropriate if risks emerge that could impede the attainment of the Committee's goals.",
        "2023-07-26": "The Committee will continue to assess additional information and its implications for monetary policy. In determining the extent of additional policy firming that may be appropriate, the Committee will take into account the cumulative tightening of monetary policy.",
        "2023-09-20": "The Committee will continue to assess additional information and its implications for monetary policy. In determining the extent of additional policy firming that may be appropriate, the Committee will take into account the cumulative tightening of monetary policy, the lags with which monetary policy affects economic activity and inflation, and economic and financial developments.",
        "2023-11-01": "The Committee will continue to assess additional information and its implications for monetary policy. In determining the extent of any additional policy firming that may be appropriate, the Committee will take into account the cumulative tightening of monetary policy.",
        "2023-12-13": "Recent indicators suggest that growth of economic activity has slowed from its strong pace in the third quarter. Job gains have moderated since earlier in the year but remain strong, and the unemployment rate has remained low. Inflation has eased over the past year but remains elevated.",
        "2024-01-31": "The Committee does not expect it will be appropriate to reduce the target range until it has gained greater confidence that inflation is moving sustainably toward 2 percent. The economic outlook is uncertain, and the Committee remains highly attentive to inflation risks.",
        "2024-03-20": "The Committee does not expect it will be appropriate to reduce the target range until it has gained greater confidence that inflation is moving sustainably toward 2 percent. Recent indicators suggest that economic activity has been expanding at a solid pace.",
        "2024-05-01": "The Committee does not expect it will be appropriate to reduce the target range until it has gained greater confidence that inflation is moving sustainably toward 2 percent. In recent months, there has been a lack of further progress toward the Committee's 2 percent inflation objective.",
        "2024-06-12": "Recent indicators suggest that economic activity has continued to expand at a moderate pace. Job gains have remained strong, and the unemployment rate has remained low. Inflation has eased over the past year but remains elevated. The Committee decided to reduce the target range for the federal funds rate.",
        "2024-07-31": "The Committee decided to reduce the target range for the federal funds rate. Recent indicators suggest that economic activity has continued to expand at a moderate pace. The Committee will continue to monitor the implications of incoming information for the economic outlook.",
        "2024-09-18": "The Committee decided to maintain the target range for the federal funds rate. Recent indicators suggest that economic activity has been expanding at a solid pace. The Committee will continue to assess additional information and its implications for monetary policy.",
        "2024-11-07": "The Committee decided to maintain the target range for the federal funds rate. The Committee will continue to monitor the implications of incoming information for the economic outlook. The Committee would be prepared to adjust the stance of monetary policy as appropriate.",
        "2024-12-18": "The Committee decided to maintain the target range for the federal funds rate. Recent indicators suggest that economic activity has been expanding at a solid pace. The Committee will continue to assess additional information and its implications for monetary policy.",
    }
    
    def __init__(self):
        """Load the FinBERT model for sentiment analysis."""
        self.tokenizer = None
        self.model = None
        self.device = None
        self.finbert_available = False
        
        global FINBERT_AVAILABLE
        if FINBERT_AVAILABLE:
            try:
                print("Loading FinBERT model (this may take a moment on first run)...")
                model_name = "ProsusAI/finbert"
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                self.model.to(self.device)
                self.model.eval()
                self.finbert_available = True
                print("FinBERT model loaded successfully")
            except Exception as e:
                print(f"Warning: Could not load FinBERT model: {e}")
                print("Sentiment analysis will use fallback method.")
                self.finbert_available = False
    
    def get_fomc_sentiment(self, text: str) -> Dict[str, float]:
        """Run sentiment analysis on FOMC statement text. Returns probabilities for positive, negative, and neutral sentiment. Negative sentiment is treated as hawkish."""
        if not self.finbert_available or self.model is None:
            # Fallback: simple heuristic based on keywords
            return self._fallback_sentiment(text)
        
        try:
            # Tokenize and encode
            inputs = self.tokenizer(text, return_tensors="pt", truncation=True, 
                                  max_length=512, padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Get predictions
            with torch.no_grad():
                outputs = self.model(**inputs)
                predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
            
            # FinBERT labels: 0=positive, 1=negative, 2=neutral
            probs = predictions[0].cpu().numpy()
            sentiment_scores = {
                'positive': float(probs[0]),
                'negative': float(probs[1]),
                'neutral': float(probs[2]),
                'hawkishness_score': float(probs[1])  # Negative = Hawkish
            }
            
            return sentiment_scores
            
        except Exception as e:
            print(f"Error in sentiment analysis: {e}")
            return self._fallback_sentiment(text)
    
    def _fallback_sentiment(self, text: str) -> Dict[str, float]:
        """Simple keyword-based sentiment when FinBERT isn't available."""
        text_lower = text.lower()
        
        # Hawkish keywords (negative sentiment)
        hawkish_keywords = ['inflation', 'tightening', 'restrictive', 'firm', 
                           'elevated', 'risks', 'uncertain', 'appropriate', 
                           'commitment', 'strongly']
        
        # Dovish keywords (positive sentiment)
        dovish_keywords = ['ease', 'moderate', 'support', 'accommodative', 
                          'confidence', 'progress', 'sustainable']
        
        hawkish_count = sum(1 for word in hawkish_keywords if word in text_lower)
        dovish_count = sum(1 for word in dovish_keywords if word in text_lower)
        total_keywords = hawkish_count + dovish_count
        
        if total_keywords == 0:
            # Neutral if no keywords found
            return {
                'positive': 0.33,
                'negative': 0.33,
                'neutral': 0.34,
                'hawkishness_score': 0.33
            }
        
        negative_prob = hawkish_count / total_keywords
        positive_prob = dovish_count / total_keywords
        neutral_prob = 1 - negative_prob - positive_prob
        
        # Normalize to ensure probabilities sum to 1
        total = negative_prob + positive_prob + neutral_prob
        if total > 0:
            negative_prob /= total
            positive_prob /= total
            neutral_prob /= total
        
        return {
            'positive': positive_prob,
            'negative': negative_prob,
            'neutral': neutral_prob,
            'hawkishness_score': negative_prob
        }
    
    def get_statement_for_date(self, date: str) -> Optional[str]:
        """Look up the FOMC statement text for a specific meeting date."""
        return self.FOMC_STATEMENTS.get(date)


class FOMCAnalyzer:
    """Calculates how FOMC meetings affect market volatility."""
    
    # FOMC meeting dates with rate changes from 2022-2024
    # Each entry is (date, rate_change_bps, description)
    FOMC_MEETINGS = [
        ("2022-03-16", 25, "First rate hike (0.25%)"),
        ("2022-05-04", 50, "Rate hike (0.50%)"),
        ("2022-06-15", 75, "Aggressive hike (0.75%)"),
        ("2022-07-27", 75, "Another 0.75% hike"),
        ("2022-09-21", 75, "Third consecutive 0.75% hike"),
        ("2022-11-02", 75, "Fourth 0.75% hike"),
        ("2022-12-14", 50, "Hike pace slows (0.50%)"),
        ("2023-02-01", 25, "Smaller hike (0.25%)"),
        ("2023-03-22", 25, "Rate hike (0.25%)"),
        ("2023-05-03", 25, "Rate hike (0.25%)"),
        ("2023-07-26", 25, "Rate hike (0.25%)"),
        ("2023-09-20", 0, "Pause - no change"),
        ("2023-11-01", 0, "Pause - no change"),
        ("2023-12-13", 0, "Pause - no change"),
        ("2024-01-31", 0, "Pause - no change"),
        ("2024-03-20", 0, "Pause - no change"),
        ("2024-05-01", 0, "Pause - no change"),
        ("2024-06-12", -25, "First rate cut (0.25%)"),
        ("2024-07-31", -25, "Second rate cut (0.25%)"),
        ("2024-09-18", 0, "Pause - no change"),
        ("2024-11-07", 0, "Pause - no change"),
        ("2024-12-18", 0, "Pause - no change"),
    ]
    
    def __init__(self, market_data: MarketData, sentiment_analyzer: Optional[SentimentAnalyzer] = None):
        """Set up the analyzer with market data and optional sentiment analyzer."""
        self.market_data = market_data
        self.spy_data = market_data.get_spy_data()
        self.sentiment_analyzer = sentiment_analyzer
        self.results = []
        
    def calculate_true_range(self, df: pd.DataFrame) -> pd.Series:
        """Compute True Range from High, Low, and Close prices."""
        high = df['High']
        low = df['Low']
        close_prev = df['Close'].shift(1)
        
        tr1 = high - low
        tr2 = abs(high - close_prev)
        tr3 = abs(low - close_prev)
        
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return true_range
    
    def calculate_normalized_volatility(self, df: pd.DataFrame, window: int = 3) -> pd.Series:
        """Calculate volatility as percentage of price using normalized true range."""
        true_range = self.calculate_true_range(df)
        normalized_vol = (true_range / df['Close']) * 100
        
        # Smooth with rolling average
        if window > 1:
            normalized_vol = normalized_vol.rolling(window=window).mean()
            
        return normalized_vol
    
    def analyze_fomc_impact(self, meeting_date: str, rate_change_bps: int, 
                           description: str, lookback_days: int = 3, 
                           lookforward_days: int = 3) -> Dict:
        """Calculate volatility and price changes around a single FOMC meeting."""
        meeting_dt = pd.to_datetime(meeting_date)
        
        # Find closest trading day to meeting date
        trading_days = self.spy_data.index
        
        # Handle timezone-aware indices
        if trading_days.tz is not None:
            if meeting_dt.tz is None:
                meeting_dt = meeting_dt.tz_localize(trading_days.tz)
            meeting_dt = meeting_dt.tz_convert(trading_days.tz)
        else:
            if meeting_dt.tz is not None:
                meeting_dt = meeting_dt.tz_localize(None)
        
        meeting_idx = trading_days.get_indexer([meeting_dt], method='nearest')[0]
        
        if meeting_idx == -1:
            return None
            
        actual_meeting_date = trading_days[meeting_idx]
        
        # Define windows
        pre_start_idx = max(0, meeting_idx - lookback_days)
        pre_end_idx = meeting_idx
        post_start_idx = meeting_idx + 1
        post_end_idx = min(len(trading_days) - 1, meeting_idx + lookforward_days + 1)
        
        # Extract pre and post periods
        pre_period = self.spy_data.iloc[pre_start_idx:pre_end_idx]
        post_period = self.spy_data.iloc[post_start_idx:post_end_idx]
        
        if len(pre_period) == 0 or len(post_period) == 0:
            return None
        
        # Calculate normalized volatility
        normalized_vol = self.calculate_normalized_volatility(self.spy_data, window=1)
        
        pre_vol = normalized_vol.iloc[pre_start_idx:pre_end_idx].mean()
        post_vol = normalized_vol.iloc[post_start_idx:post_end_idx].mean()
        
        # Calculate directional drift
        close_pre = pre_period['Close'].iloc[-1]
        close_post = post_period['Close'].iloc[-1]
        directional_drift = ((close_post - close_pre) / close_pre) * 100
        
        # Volatility spike percentage
        if pre_vol > 0:
            vol_spike_pct = ((post_vol - pre_vol) / pre_vol) * 100
        else:
            vol_spike_pct = 0
        
        result = {
            'meeting_date': actual_meeting_date.strftime('%Y-%m-%d'),
            'description': description,
            'rate_change_bps': rate_change_bps,
            'rate_change_pct': rate_change_bps / 100,
            'pre_volatility': pre_vol,
            'post_volatility': post_vol,
            'volatility_spike_pct': vol_spike_pct,
            'directional_drift_pct': directional_drift,
            'close_pre': close_pre,
            'close_post': close_post
        }
        
        # Include sentiment scores if analyzer is available
        if self.sentiment_analyzer:
            statement_text = self.sentiment_analyzer.get_statement_for_date(meeting_date)
            if statement_text:
                sentiment_scores = self.sentiment_analyzer.get_fomc_sentiment(statement_text)
                result['sentiment_positive'] = sentiment_scores['positive']
                result['sentiment_negative'] = sentiment_scores['negative']
                result['sentiment_neutral'] = sentiment_scores['neutral']
                result['hawkishness_score'] = sentiment_scores['hawkishness_score']
            else:
                # Use default values when statement is missing
                result['sentiment_positive'] = 0.33
                result['sentiment_negative'] = 0.33
                result['sentiment_neutral'] = 0.34
                result['hawkishness_score'] = 0.33
        
        return result
    
    def run_analysis(self) -> pd.DataFrame:
        """Process all FOMC meetings and return results as a DataFrame."""
        print("\nAnalyzing FOMC meeting impacts...")
        
        for meeting_date, rate_change_bps, description in self.FOMC_MEETINGS:
            result = self.analyze_fomc_impact(meeting_date, rate_change_bps, description)
            if result:
                self.results.append(result)
                print(f"Analyzed {meeting_date}: {description}")
        
        if not self.results:
            print("Warning: No valid results generated.")
            return pd.DataFrame()
        
        results_df = pd.DataFrame(self.results)
        results_df['meeting_date'] = pd.to_datetime(results_df['meeting_date'])
        results_df = results_df.sort_values('meeting_date')
        
        print(f"\nCompleted analysis for {len(results_df)} FOMC meetings")
        return results_df


class Visualizer:
    """Generates charts and plots from the analysis results."""
    
    def __init__(self, results_df: pd.DataFrame):
        """Store the results dataframe for plotting."""
        self.results_df = results_df
    
    def plot_volatility_spikes(self, save_path: str = "fomc_volatility_spikes.png"):
        """Create a bar chart of volatility spikes for each FOMC meeting."""
        fig, ax = plt.subplots(figsize=(16, 8))
        
        # Color bars by rate change direction
        colors = self.results_df['rate_change_bps'].apply(
            lambda x: 'red' if x > 0 else ('green' if x < 0 else 'gray')
        )
        
        bars = ax.bar(
            range(len(self.results_df)),
            self.results_df['volatility_spike_pct'],
            color=colors,
            alpha=0.7,
            edgecolor='black',
            linewidth=0.5
        )
        
        # Add value labels on bars
        for i, (idx, row) in enumerate(self.results_df.iterrows()):
            height = row['volatility_spike_pct']
            ax.text(i, height + (5 if height >= 0 else -10),
                   f'{height:.1f}%',
                   ha='center', va='bottom' if height >= 0 else 'top',
                   fontsize=8, fontweight='bold')
        
        # Format x-axis
        date_labels = [pd.to_datetime(d).strftime('%Y-%m') for d in self.results_df['meeting_date']]
        ax.set_xticks(range(len(self.results_df)))
        ax.set_xticklabels(date_labels, rotation=45, ha='right')
        
        ax.set_xlabel('FOMC Meeting Date', fontsize=12, fontweight='bold')
        ax.set_ylabel('Market Volatility Spike (%)', fontsize=12, fontweight='bold')
        ax.set_title('FOMC Meeting Impact: Market Volatility Spike Analysis\n' +
                     'Red = Rate Hike | Green = Rate Cut | Gray = No Change',
                     fontsize=14, fontweight='bold', pad=20)
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved volatility spike chart to {save_path}")
        plt.show()
    
    def plot_rate_vs_return(self, save_path: str = "fomc_rate_vs_return.png"):
        """Scatter plot comparing Fed rate changes to S&P 500 returns."""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        scatter = ax.scatter(
            self.results_df['rate_change_pct'],
            self.results_df['directional_drift_pct'],
            s=150,
            alpha=0.6,
            c=self.results_df['rate_change_bps'],
            cmap='RdYlGn',
            edgecolors='black',
            linewidth=1.5
        )
        
        # Add labels for each point
        for idx, row in self.results_df.iterrows():
            date_str = pd.to_datetime(row['meeting_date']).strftime('%Y-%m')
            ax.annotate(date_str,
                       (row['rate_change_pct'], row['directional_drift_pct']),
                       fontsize=7, alpha=0.7,
                       xytext=(5, 5), textcoords='offset points')
        
        # Add regression line
        x = self.results_df['rate_change_pct']
        y = self.results_df['directional_drift_pct']
        z = np.polyfit(x, y, 1)
        p = np.poly1d(z)
        ax.plot(x, p(x), "r--", alpha=0.8, linewidth=2, label=f'Trend: y={z[0]:.2f}x+{z[1]:.2f}')
        
        # Calculate correlation
        correlation = np.corrcoef(x, y)[0, 1]
        
        ax.set_xlabel('Fed Rate Change (Percentage Points)', fontsize=12, fontweight='bold')
        ax.set_ylabel('S&P 500 Return (%)', fontsize=12, fontweight='bold')
        ax.set_title(f'Fed Rate Change vs. S&P 500 Return\n' +
                     f'Correlation: {correlation:.3f}',
                     fontsize=14, fontweight='bold', pad=20)
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8, alpha=0.3)
        ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8, alpha=0.3)
        ax.grid(alpha=0.3, linestyle='--')
        ax.legend()
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Rate Change (Basis Points)', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved rate vs return chart to {save_path}")
        plt.show()
    
    def plot_sentiment_vs_return(self, save_path: str = "fomc_sentiment_vs_return.png"):
        """Scatter plot showing relationship between sentiment scores and market returns."""
        if 'hawkishness_score' not in self.results_df.columns:
            print("Warning: Sentiment data not available. Skipping sentiment visualization.")
            return
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        scatter = ax.scatter(
            self.results_df['hawkishness_score'],
            self.results_df['directional_drift_pct'],
            s=150,
            alpha=0.6,
            c=self.results_df['volatility_spike_pct'],
            cmap='YlOrRd',
            edgecolors='black',
            linewidth=1.5
        )
        
        # Add labels for each point
        for idx, row in self.results_df.iterrows():
            date_str = pd.to_datetime(row['meeting_date']).strftime('%Y-%m')
            ax.annotate(date_str,
                       (row['hawkishness_score'], row['directional_drift_pct']),
                       fontsize=7, alpha=0.7,
                       xytext=(5, 5), textcoords='offset points')
        
        # Add regression line
        x = self.results_df['hawkishness_score']
        y = self.results_df['directional_drift_pct']
        z = np.polyfit(x, y, 1)
        p = np.poly1d(z)
        ax.plot(x, p(x), "r--", alpha=0.8, linewidth=2, label=f'Trend: y={z[0]:.2f}x+{z[1]:.2f}')
        
        # Calculate correlation
        correlation = np.corrcoef(x, y)[0, 1]
        
        ax.set_xlabel('FinBERT Hawkishness Score (Negative Sentiment Probability)', 
                     fontsize=12, fontweight='bold')
        ax.set_ylabel('S&P 500 Return (%)', fontsize=12, fontweight='bold')
        ax.set_title(f'FinBERT Sentiment Score vs. S&P 500 Return\n' +
                     f'Correlation: {correlation:.3f} | Higher Hawkishness = More Negative Sentiment',
                     fontsize=14, fontweight='bold', pad=20)
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8, alpha=0.3)
        ax.grid(alpha=0.3, linestyle='--')
        ax.legend()
        
        # Add colorbar for volatility
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Volatility Spike (%)', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved sentiment vs return chart to {save_path}")
        plt.show()
    
    def plot_sentiment_vs_volatility(self, save_path: str = "fomc_sentiment_vs_volatility.png"):
        """Scatter plot correlating sentiment scores with volatility spikes."""
        if 'hawkishness_score' not in self.results_df.columns:
            print("Warning: Sentiment data not available. Skipping sentiment visualization.")
            return
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        scatter = ax.scatter(
            self.results_df['hawkishness_score'],
            self.results_df['volatility_spike_pct'],
            s=150,
            alpha=0.6,
            c=self.results_df['rate_change_bps'],
            cmap='RdYlGn',
            edgecolors='black',
            linewidth=1.5
        )
        
        # Add labels for each point
        for idx, row in self.results_df.iterrows():
            date_str = pd.to_datetime(row['meeting_date']).strftime('%Y-%m')
            ax.annotate(date_str,
                       (row['hawkishness_score'], row['volatility_spike_pct']),
                       fontsize=7, alpha=0.7,
                       xytext=(5, 5), textcoords='offset points')
        
        # Add regression line
        x = self.results_df['hawkishness_score']
        y = self.results_df['volatility_spike_pct']
        z = np.polyfit(x, y, 1)
        p = np.poly1d(z)
        ax.plot(x, p(x), "r--", alpha=0.8, linewidth=2, label=f'Trend: y={z[0]:.2f}x+{z[1]:.2f}')
        
        # Calculate correlation
        correlation = np.corrcoef(x, y)[0, 1]
        
        ax.set_xlabel('FinBERT Hawkishness Score (Negative Sentiment Probability)', 
                     fontsize=12, fontweight='bold')
        ax.set_ylabel('Market Volatility Spike (%)', fontsize=12, fontweight='bold')
        ax.set_title(f'FinBERT Sentiment vs. Market Volatility\n' +
                     f'Correlation: {correlation:.3f} | More Hawkish Sentiment → Higher Volatility',
                     fontsize=14, fontweight='bold', pad=20)
        ax.grid(alpha=0.3, linestyle='--')
        ax.legend()
        
        # Add colorbar for rate change
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Rate Change (Basis Points)', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved sentiment vs volatility chart to {save_path}")
        plt.show()
    
    def print_summary_statistics(self):
        """Print summary statistics of the analysis."""
        print("\n" + "="*80)
        print("FEDSCOPE ANALYSIS SUMMARY")
        print("="*80)
        
        print(f"\nTotal FOMC Meetings Analyzed: {len(self.results_df)}")
        print(f"Date Range: {self.results_df['meeting_date'].min().strftime('%Y-%m-%d')} to "
              f"{self.results_df['meeting_date'].max().strftime('%Y-%m-%d')}")
        
        print("\n--- Volatility Impact ---")
        print(f"Average Volatility Spike: {self.results_df['volatility_spike_pct'].mean():.2f}%")
        print(f"Median Volatility Spike: {self.results_df['volatility_spike_pct'].median():.2f}%")
        print(f"Max Volatility Spike: {self.results_df['volatility_spike_pct'].max():.2f}%")
        print(f"Min Volatility Spike: {self.results_df['volatility_spike_pct'].min():.2f}%")
        
        print("\n--- Market Directional Impact ---")
        print(f"Average S&P 500 Return: {self.results_df['directional_drift_pct'].mean():.2f}%")
        print(f"Median S&P 500 Return: {self.results_df['directional_drift_pct'].median():.2f}%")
        
        print("\n--- Rate Change Analysis ---")
        hikes = self.results_df[self.results_df['rate_change_bps'] > 0]
        cuts = self.results_df[self.results_df['rate_change_bps'] < 0]
        pauses = self.results_df[self.results_df['rate_change_bps'] == 0]
        
        print(f"Rate Hikes: {len(hikes)} meetings")
        if len(hikes) > 0:
            print(f"  - Avg Volatility Spike: {hikes['volatility_spike_pct'].mean():.2f}%")
            print(f"  - Avg S&P 500 Return: {hikes['directional_drift_pct'].mean():.2f}%")
        
        print(f"Rate Cuts: {len(cuts)} meetings")
        if len(cuts) > 0:
            print(f"  - Avg Volatility Spike: {cuts['volatility_spike_pct'].mean():.2f}%")
            print(f"  - Avg S&P 500 Return: {cuts['directional_drift_pct'].mean():.2f}%")
        
        print(f"Pauses (No Change): {len(pauses)} meetings")
        if len(pauses) > 0:
            print(f"  - Avg Volatility Spike: {pauses['volatility_spike_pct'].mean():.2f}%")
            print(f"  - Avg S&P 500 Return: {pauses['directional_drift_pct'].mean():.2f}%")
        
        print("\n--- Correlation Analysis ---")
        correlation = np.corrcoef(
            self.results_df['rate_change_pct'],
            self.results_df['directional_drift_pct']
        )[0, 1]
        print(f"Rate Change vs. S&P 500 Return Correlation: {correlation:.3f}")
        
        # Sentiment analysis summary if available
        if 'hawkishness_score' in self.results_df.columns:
            print("\n--- Sentiment Analysis (FinBERT) ---")
            print(f"Average Hawkishness Score: {self.results_df['hawkishness_score'].mean():.3f}")
            print(f"Median Hawkishness Score: {self.results_df['hawkishness_score'].median():.3f}")
            
            # Correlation: Sentiment vs Volatility
            sentiment_vol_corr = np.corrcoef(
                self.results_df['hawkishness_score'],
                self.results_df['volatility_spike_pct']
            )[0, 1]
            print(f"Hawkishness vs. Volatility Spike Correlation: {sentiment_vol_corr:.3f}")
            
            # Correlation: Sentiment vs Return
            sentiment_return_corr = np.corrcoef(
                self.results_df['hawkishness_score'],
                self.results_df['directional_drift_pct']
            )[0, 1]
            print(f"Hawkishness vs. S&P 500 Return Correlation: {sentiment_return_corr:.3f}")
        
        print("="*80 + "\n")


def main():
    """Main execution function."""
    print("="*80)
    print("FEDSCOPE: FOMC Impact Analysis Tool")
    print("Quantifying Event-Driven Volatility and Regime Shifts")
    print("="*80)
    
    # Fetch market data
    market_data = MarketData(start_date="2020-01-01")
    data_dict = market_data.fetch_data(['SPY', '^TNX'])
    
    if 'SPY' not in data_dict:
        print("Error: Could not fetch SPY data. Exiting.")
        return
    
    # Initialize sentiment analyzer
    print("\n" + "="*80)
    print("Initializing AI/NLP Layer: FinBERT Sentiment Analysis")
    print("="*80)
    sentiment_analyzer = SentimentAnalyzer()
    
    # Run FOMC analysis with sentiment
    analyzer = FOMCAnalyzer(market_data, sentiment_analyzer)
    results_df = analyzer.run_analysis()
    
    if results_df.empty:
        print("Error: No analysis results generated. Exiting.")
        return
    
    # Generate visualizations
    visualizer = Visualizer(results_df)
    visualizer.print_summary_statistics()
    visualizer.plot_volatility_spikes()
    visualizer.plot_rate_vs_return()
    
    # Generate sentiment-based visualizations
    if 'hawkishness_score' in results_df.columns:
        print("\n" + "="*80)
        print("Generating Sentiment Visualizations")
        print("="*80)
        visualizer.plot_sentiment_vs_return()
        visualizer.plot_sentiment_vs_volatility()
    
    # Save results to CSV
    results_df.to_csv('fomc_analysis_results.csv', index=False)
    print("Saved analysis results to fomc_analysis_results.csv")
    
    print("\n" + "="*80)
    print("Analysis complete! Check the generated charts and CSV file.")
    print("="*80)


if __name__ == "__main__":
    main()

