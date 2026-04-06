# Trading with Sentiment Analysis

This project is a simple trading bot that reads financial news, understands the tone of that news using FinBERT, and then decides whether to buy, sell, or hold.

Right now, it runs in backtesting mode (simulation) using Yahoo historical market data, so you can test ideas safely before moving to paper or live trading.

## What this project does

At a high level, the bot follows this flow:

1. Fetch recent news for a stock (default: `SPY`).
2. Run sentiment analysis on that news (`positive`, `negative`, or `neutral`).
3. Check confidence score from the model.
4. Make a trading decision based on the result.

If sentiment is strongly positive, it buys.  
If sentiment is strongly negative, it sells.  
If confidence is low or sentiment is neutral, it holds.

## Project files

- `tradingbot.py`  
  Main strategy and backtest runner.
- `finbert_utils.py`  
  Loads FinBERT model and returns sentiment + confidence.
- `.env`  
  Config values like symbol, threshold, and backtest days.
- `requirements.txt`  
  Full dependency list.

## Key terms explained in plain English

- **Sentiment analysis**: AI reading text and classifying tone as good, bad, or neutral.
- **FinBERT**: A BERT model trained specifically on financial language (better for market news than generic sentiment models).
- **Tokenization**: Converting text into numeric IDs so the model can process it.
- **Logits**: Raw model scores before conversion to probabilities.
- **Softmax**: Math step that turns raw scores into probabilities that add up to 1.
- **Confidence threshold**: Minimum probability required before taking action (default is `0.6`).
- **Backtesting**: Testing strategy decisions on historical data instead of real money.

## How the sentiment part works

Inside `finbert_utils.py`:

1. News headlines/summaries are tokenized.
2. FinBERT predicts class scores for each news item.
3. Scores are combined to get one overall market tone.
4. Softmax converts that into probabilities.
5. Highest probability class becomes the final sentiment.

The function returns:

- confidence score
- final sentiment label

## Current trading logic

On each trading iteration:

1. Get recent news.
2. Analyze sentiment.
3. If `positive` and confidence >= threshold:
   - buy using around 50% of available cash (if not already holding).
4. If `negative` and confidence >= threshold:
   - sell existing position.
5. Otherwise:
   - hold.

## Setup

### 1) Create and activate a virtual environment

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 2) Install dependencies

If full `requirements.txt` fails on your machine (common with pinned CUDA packages), install the minimum needed for this project:

```bash
pip install lumibot yfinance polygon-api-client python-dotenv transformers torch
```

### 3) Configure `.env`

```env
SYMBOL=SPY
SENTIMENT_THRESHOLD=0.6
BACKTEST_DAYS=30
POLYGON_API_KEY=your_polygon_key_here
```

`POLYGON_API_KEY` is optional. If it is not set, the bot falls back to Yahoo Finance news.

### 4) Run the bot

```bash
python tradingbot.py
```

## Reading the output

During run, you will see:

- FinBERT model loading logs (first run may take longer).
- Backtest progress percentage.
- Final portfolio value at the end (`Val: ...`).

If final value stays near starting value, it usually means the strategy found few high-confidence signals in that period.

## Important notes

- This project currently uses **pretrained FinBERT inference only** (no fine-tuning is implemented).
- It is a good learning and experimentation base, not production-ready trading infrastructure.
- Always validate with long backtests and paper trading before considering live execution.

## Possible next improvements

- Add risk controls (stop-loss, max position sizing, daily loss limit).
- Add multiple symbols instead of one.
- Combine sentiment with technical indicators.
- Add clearer performance reporting (returns, drawdown, win rate, Sharpe ratio).
