FedScope: FOMC Impact Analysis Tool

A Python tool for analyzing how Federal Open Market Committee meetings affect market volatility. Combines traditional financial metrics with sentiment analysis using FinBERT.

What it does

The tool fetches market data for SPY and Treasury yields, calculates volatility metrics around FOMC meeting dates, and uses natural language processing to analyze the sentiment of FOMC statements. It generates visualizations showing correlations between Fed policy changes, market volatility, and returns.

Features

Market data collection from Yahoo Finance for SPY and 10-year Treasury yields from 2020 to present. Calculates normalized true range volatility and measures directional price movements around FOMC meetings.

Sentiment analysis using FinBERT model to process FOMC statement text and compute hawkishness scores. Maps sentiment to market volatility and return patterns.

Visualizations include bar charts for volatility spikes, scatter plots comparing rate changes to market returns, and sentiment analysis charts showing how statement tone relates to market behavior.

Installation

First time setup requires creating a virtual environment. Navigate to the project directory and run:

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

On macOS systems, use python3 and pip3 instead of python and pip if those commands are not available.

Running the analysis

Activate the virtual environment and run the main script:

source venv/bin/activate
python3 main.py

Alternatively, use the provided run script:

./run.sh

What happens when you run it

The script fetches market data from Yahoo Finance for SPY and TNX. This typically takes about 30 seconds depending on connection speed.

On first run, it downloads the FinBERT model which is about 500MB. This only happens once and the model is cached for future runs.

It processes 22 FOMC meetings from 2022 through 2024, calculating volatility metrics and sentiment scores for each meeting.

It generates four visualization files saved as PNG images and exports a CSV file with all the analysis results.

Output files

fomc_volatility_spikes.png shows volatility changes around each FOMC meeting as a bar chart.

fomc_rate_vs_return.png scatter plot comparing Fed rate changes to S&P 500 returns.

fomc_sentiment_vs_return.png scatter plot showing relationship between statement sentiment and market returns.

fomc_sentiment_vs_volatility.png scatter plot correlating sentiment scores with volatility spikes.

fomc_analysis_results.csv contains all the calculated metrics in tabular format.

System requirements

Python 3.10 or higher is required. An internet connection is needed for downloading market data and the FinBERT model. Plan for about 2GB of disk space to store the model files after first run.

Common issues

If python or pip commands are not found, try using python3 and pip3. On macOS these are usually installed through Homebrew.

If FinBERT fails to load, the script automatically switches to a keyword-based fallback method for sentiment analysis. Make sure PyTorch and transformers are installed correctly.

If data fetching fails, check your internet connection. Yahoo Finance sometimes has rate limits, so waiting a few minutes before retrying can help.

What the analysis shows

The results demonstrate that more hawkish sentiment in FOMC statements correlates with higher market volatility. Rate hikes tend to correspond with negative market returns. There are clear event-driven volatility patterns that occur around FOMC meeting dates.
