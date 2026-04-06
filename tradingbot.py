from lumibot.backtesting import YahooDataBacktesting
from lumibot.strategies.strategy import Strategy
from datetime import datetime, timedelta
from finbert_utils import estimate_sentiment
import os
import yfinance as yf
from dotenv import load_dotenv

try:
    from polygon import RESTClient as PolygonClient
except ImportError:
    PolygonClient = None

# Load environment variables
load_dotenv()


class SentimentStrategy(Strategy):
    """
    Trading strategy that uses sentiment analysis of financial news
    to make trading decisions.
    """
    
    def initialize(self, symbol="SPY", sentiment_threshold=0.6):
        """
        Initialize the strategy with parameters.
        
        Parameters:
        symbol: Stock symbol to trade (default: SPY)
        sentiment_threshold: Minimum confidence threshold for sentiment (default: 0.6)
        """
        self.symbol = symbol
        self.sentiment_threshold = sentiment_threshold
        self.last_trade_time = None
        self.trade_interval = timedelta(hours=1)  # Trade at most once per hour
        
        # Initialize Polygon client for news
        polygon_api_key = os.getenv("POLYGON_API_KEY")
        if polygon_api_key and PolygonClient is not None:
            self.polygon_client = PolygonClient(polygon_api_key)
        else:
            self.polygon_client = None
            print("Warning: Polygon client/key not available. Using Yahoo Finance news fallback.")
        
        # Set sleeptime to check for trades every hour
        self.sleeptime = 3600  # 1 hour in seconds
        
    def get_news(self, symbol, days_back=1):
        """
        Fetch recent news articles for a given symbol.
        
        Parameters:
        symbol: Stock symbol
        days_back: Number of days to look back for news
        
        Returns:
        List of news headlines/descriptions
        """
        news_items = []
        
        try:
            # Try using Polygon API if available
            if self.polygon_client:
                end_date = datetime.now()
                start_date = end_date - timedelta(days=days_back)
                
                # Get news from Polygon
                news = self.polygon_client.list_ticker_news(
                    ticker=symbol,
                    limit=10,
                    order="desc"
                )
                
                for article in news:
                    if hasattr(article, 'title') and article.title:
                        news_items.append(article.title)
                    if hasattr(article, 'description') and article.description:
                        news_items.append(article.description)
            
            # Fallback: Use Yahoo Finance news if Polygon is not available
            if not news_items:
                ticker = yf.Ticker(symbol)
                for article in (ticker.news or [])[:10]:
                    title = article.get("title")
                    summary = article.get("summary")
                    if title:
                        news_items.append(title)
                    if summary:
                        news_items.append(summary)
        
        except Exception as e:
            self.log_message(f"Error fetching news: {str(e)}")
        
        return news_items
    
    def on_trading_iteration(self):
        """
        Main trading logic executed on each iteration.
        """
        # Check if enough time has passed since last trade
        if self.last_trade_time:
            time_since_last_trade = datetime.now() - self.last_trade_time
            if time_since_last_trade < self.trade_interval:
                return
        
        # Fetch recent news
        self.log_message(f"Fetching news for {self.symbol}...")
        news_items = self.get_news(self.symbol, days_back=1)
        
        if not news_items:
            self.log_message(f"No news found for {self.symbol}. Skipping trade.")
            return
        
        # Analyze sentiment
        self.log_message(f"Analyzing sentiment for {len(news_items)} news items...")
        try:
            probability, sentiment = estimate_sentiment(news_items)
            self.log_message(f"Sentiment: {sentiment} (confidence: {probability:.2f})")
        except Exception as e:
            self.log_message(f"Error analyzing sentiment: {str(e)}")
            return
        
        # Get current position
        position = self.get_position(self.symbol)
        quantity = abs(position.quantity) if position and position.quantity else 0
        
        # Make trading decision based on sentiment
        if sentiment == "positive" and probability >= self.sentiment_threshold:
            # Positive sentiment: Buy or increase position
            if quantity == 0:
                # Calculate order size (use 50% of available cash)
                cash = self.get_cash()
                price = self.get_last_price(self.symbol)
                if price:
                    order_quantity = int((cash * 0.5) / price)
                    if order_quantity > 0:
                        order = self.create_order(self.symbol, order_quantity, "buy")
                        self.submit_order(order)
                        self.log_message(f"Buying {order_quantity} shares of {self.symbol} due to positive sentiment")
                        self.last_trade_time = datetime.now()
            else:
                self.log_message(f"Already holding {quantity} shares of {self.symbol}. Holding position.")
        
        elif sentiment == "negative" and probability >= self.sentiment_threshold:
            # Negative sentiment: Sell or reduce position
            if quantity > 0:
                # Sell all shares
                order = self.create_order(self.symbol, quantity, "sell")
                self.submit_order(order)
                self.log_message(f"Selling {quantity} shares of {self.symbol} due to negative sentiment")
                self.last_trade_time = datetime.now()
            else:
                self.log_message(f"No position in {self.symbol}. No action taken.")
        
        else:
            # Neutral sentiment or low confidence: Hold
            self.log_message(f"Sentiment is {sentiment} with confidence {probability:.2f}. Holding position.")


if __name__ == "__main__":
    # Backtesting configuration
    symbol = os.getenv("SYMBOL", "SPY")
    sentiment_threshold = float(os.getenv("SENTIMENT_THRESHOLD", "0.6"))
    backtest_days = int(os.getenv("BACKTEST_DAYS", "30"))

    end_date = datetime.now()
    start_date = end_date - timedelta(days=backtest_days)

    print("Starting sentiment strategy in YahooDataBacktesting mode...")
    print(f"Symbol: {symbol}")
    print(f"Sentiment threshold: {sentiment_threshold}")
    print(f"Backtest window: {start_date.date()} -> {end_date.date()}")

    # NOTE: News sentiment still uses currently available article feeds.
    # This runs without Alpaca credentials and is useful for dry-run testing.
    SentimentStrategy.backtest(
        YahooDataBacktesting,
        start_date,
        end_date,
        parameters={
            "symbol": symbol,
            "sentiment_threshold": sentiment_threshold,
        },
    )
