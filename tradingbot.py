from lumibot.brokers import Alpaca
from lumibot.backtesting import YahooDataBacktesting
from lumibot.strategies.strategy import Strategy
from lumibot.traders import Trader
from datetime import datetime, timedelta
from alpaca_trade_api import REST
from polygon import RESTClient as PolygonClient
from finbert_utils import estimate_sentiment
import os
from dotenv import load_dotenv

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
        if polygon_api_key:
            self.polygon_client = PolygonClient(polygon_api_key)
        else:
            self.polygon_client = None
            print("Warning: POLYGON_API_KEY not found. News fetching may be limited.")
        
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
            
            # Fallback: Use Alpaca news API if Polygon is not available
            if not news_items:
                alpaca_api = REST(
                    os.getenv("ALPACA_API_KEY"),
                    os.getenv("ALPACA_SECRET_KEY"),
                    base_url=os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")
                )
                
                end_time = datetime.now()
                start_time = end_time - timedelta(days=days_back)
                
                news = alpaca_api.get_news(
                    symbol=symbol,
                    start=start_time.strftime("%Y-%m-%d"),
                    end=end_time.strftime("%Y-%m-%d"),
                    limit=10
                )
                
                for article in news:
                    if hasattr(article, 'headline') and article.headline:
                        news_items.append(article.headline)
                    if hasattr(article, 'summary') and article.summary:
                        news_items.append(article.summary)
        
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
    # Configuration
    ALPACA_CONFIG = {
        "API_KEY": os.getenv("ALPACA_API_KEY"),
        "API_SECRET": os.getenv("ALPACA_SECRET_KEY"),
        "BASE_URL": os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets"),
    }
    
    # Check if API keys are set
    if not ALPACA_CONFIG["API_KEY"] or not ALPACA_CONFIG["API_SECRET"]:
        print("Error: ALPACA_API_KEY and ALPACA_SECRET_KEY must be set in environment variables or .env file")
        print("\nPlease create a .env file with:")
        print("ALPACA_API_KEY=your_api_key")
        print("ALPACA_SECRET_KEY=your_secret_key")
        print("ALPACA_BASE_URL=https://paper-api.alpaca.markets  # Optional, defaults to paper trading")
        print("POLYGON_API_KEY=your_polygon_key  # Optional, for better news access")
        exit(1)
    
    # Create broker
    broker = Alpaca(ALPACA_CONFIG)
    
    # Create strategy
    strategy = SentimentStrategy(
        broker=broker,
        symbol="SPY",  # Trade SPY ETF (S&P 500)
        sentiment_threshold=0.6  # Minimum confidence for sentiment-based trades
    )
    
    # Create trader
    trader = Trader()
    trader.add_strategy(strategy)
    
    # Run the trader
    print("Starting sentiment-based trading bot...")
    print(f"Trading symbol: {strategy.symbol}")
    print(f"Sentiment threshold: {strategy.sentiment_threshold}")
    print("Press Ctrl+C to stop")
    
    try:
        trader.run_all()
    except KeyboardInterrupt:
        print("\nStopping trader...")
        trader.stop_all()
