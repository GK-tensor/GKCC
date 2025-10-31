# nlp.py - ENHANCED NEWS SENTIMENT ANALYSIS (PROFESSIONAL VERSION)
import logging
import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Union
import re
import time
from datetime import datetime, timedelta

# Machine Learning imports with fallbacks
try:
    import torch
    from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
    from transformers import logging as hf_logging

    TRANSFORMERS_AVAILABLE = True
    hf_logging.set_verbosity_error()
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logging.warning("Transformers library not available. FinBERT will be disabled.")

# NLP libraries with fallbacks
try:
    import nltk
    from nltk.sentiment import SentimentIntensityAnalyzer
    from nltk.corpus import stopwords

    NLTK_AVAILABLE = True
    # Download required NLTK data
    try:
        nltk.download('vader_lexicon', quiet=True)
        nltk.download('stopwords', quiet=True)
    except:
        pass
except ImportError:
    NLTK_AVAILABLE = False
    logging.warning("NLTK library not available. VADER sentiment will be disabled.")

try:
    from textblob import TextBlob

    TEXTBLOB_AVAILABLE = True
except ImportError:
    TEXTBLOB_AVAILABLE = False
    logging.warning("TextBlob library not available. TextBlob sentiment will be disabled.")

logger = logging.getLogger(__name__)


class EnhancedNewsSentiment:
    """Enhanced news sentiment analysis with multiple models and robust fallbacks"""

    def __init__(self,
                 model_name: str = "ProsusAI/finbert",
                 max_chars: int = 512,
                 use_fallback: bool = True,
                 cache_size: int = 1000,
                 timeout: int = 30):

        self.model_name = model_name
        self.max_chars = max_chars
        self.use_fallback = use_fallback
        self.timeout = timeout
        self.cache = {}
        self.cache_size = cache_size
        self.finbert_ok = False
        self.finbert_pipe = None

        # Initialize FinBERT if available
        if TRANSFORMERS_AVAILABLE:
            self._initialize_finbert()
        else:
            logger.warning("Transformers not available. FinBERT disabled.")
            self.use_fallback = True  # Force fallback if transformers unavailable

        # Initialize fallback models if requested and available
        if self.use_fallback:
            if NLTK_AVAILABLE:
                self.vader = SentimentIntensityAnalyzer()
                self.stop_words = set(stopwords.words('english'))
            else:
                self.vader = None
                logger.warning("NLTK not available. VADER sentiment disabled.")
        else:
            self.vader = None

        logger.info(f"News sentiment analyzer initialized. FinBERT: {self.finbert_ok}, Fallbacks: {self.use_fallback}")

    def _initialize_finbert(self):
        """Initialize FinBERT model with error handling"""
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)

            device = 0 if torch.cuda.is_available() else -1
            self.finbert_pipe = pipeline(
                "text-classification",
                model=self.model,
                tokenizer=self.tokenizer,
                device=device,
                truncation=True,
                max_length=self.max_chars
            )
            self.finbert_ok = True
            logger.info(f"Successfully loaded FinBERT model: {self.model_name}")

        except Exception as e:
            logger.error(f"FinBERT initialization failed: {e}")
            self.finbert_ok = False
            self.finbert_pipe = None
            # Ensure fallback is enabled if FinBERT fails
            self.use_fallback = True

    def _preprocess_text(self, text: str) -> str:
        """Robust text preprocessing for sentiment analysis"""
        if not text or not isinstance(text, str):
            return ""

        try:
            # Remove URLs, special characters, and extra spaces
            text = re.sub(r'http\S+', '', text)
            text = re.sub(r'[^a-zA-Z\s]', ' ', text)  # Replace special chars with space
            text = re.sub(r'\s+', ' ', text).strip().lower()

            # Remove stopwords if available
            if self.use_fallback and hasattr(self, 'stop_words'):
                words = text.split()
                words = [word for word in words if word not in self.stop_words and len(word) > 2]
                text = ' '.join(words)

            return text[:self.max_chars]

        except Exception as e:
            logger.warning(f"Text preprocessing failed: {e}")
            return text[:self.max_chars] if text else ""

    def _get_cached_sentiment(self, text: str) -> Optional[Dict]:
        """Get cached sentiment result with hash collision protection"""
        if not text:
            return None

        text_hash = hash(text)
        return self.cache.get(text_hash)

    def _cache_sentiment(self, text: str, sentiment: Dict):
        """Cache sentiment result with size management"""
        if not text:
            return

        if len(self.cache) >= self.cache_size:
            # Remove oldest entry using LRU strategy
            oldest_key = next(iter(self.cache))
            self.cache.pop(oldest_key)

        text_hash = hash(text)
        self.cache[text_hash] = sentiment

    def analyze_sentiment(self, text: str) -> Dict[str, float]:
        """Analyze sentiment using multiple methods with better fallback handling"""

        # Input validation - more lenient
        if not text or not isinstance(text, str) or len(text.strip()) < 10:
            return self._get_neutral_sentiment()

        # Check cache first
        cached = self._get_cached_sentiment(text)
        if cached:
            return cached

        # Preprocess text - more aggressive cleaning
        processed_text = self._preprocess_text(text)
        if not processed_text or len(processed_text.split()) < 3:  # At least 3 words
            return self._get_neutral_sentiment()

        sentiment_results = {}

        # Try FinBERT first if available and working
        if self.finbert_ok and self.finbert_pipe:
            try:
                result = self.finbert_pipe(processed_text, truncation=True, max_length=512)[0]
                label = result["label"].lower()
                score = result["score"]

                sentiment_results = self._parse_finbert_result(label, score)
                logger.debug(f"FinBERT analysis: {label} ({score:.3f})")

            except Exception as e:
                logger.warning(f"FinBERT analysis failed: {e}")
                self.finbert_ok = False  # Disable FinBERT after failure
                sentiment_results = {}

        # Fallback to other methods if FinBERT failed or not available
        if not sentiment_results and self.use_fallback:
            sentiment_results = self._fallback_sentiment_analysis(processed_text)

        # If all methods failed, try to extract sentiment from keywords
        if not sentiment_results:
            sentiment_results = self._keyword_based_sentiment(text)

        # Cache the result
        self._cache_sentiment(text, sentiment_results)

        return sentiment_results

    def _keyword_based_sentiment(self, text: str) -> Dict[str, float]:
        """Simple keyword-based sentiment analysis as final fallback"""
        positive_keywords = ['up', 'rise', 'gain', 'bull', 'positive', 'strong', 'beat', 'exceed', 'growth']
        negative_keywords = ['down', 'fall', 'drop', 'bear', 'negative', 'weak', 'miss', 'decline', 'loss']

        text_lower = text.lower()

        pos_count = sum(1 for word in positive_keywords if word in text_lower)
        neg_count = sum(1 for word in negative_keywords if word in text_lower)

        total = pos_count + neg_count
        if total == 0:
            return self._get_neutral_sentiment()

        positive_score = pos_count / total
        negative_score = neg_count / total
        compound = positive_score - negative_score

        return {
            "positive": positive_score,
            "negative": negative_score,
            "neutral": max(0.0, 1.0 - positive_score - negative_score),
            "compound": compound,
            "model": "keyword"
        }

    def _parse_finbert_result(self, label: str, score: float) -> Dict[str, float]:
        """Parse FinBERT result into standardized format"""
        if "positive" in label:
            return {
                "positive": float(score),
                "negative": 0.0,
                "neutral": max(0.0, 1.0 - score),
                "compound": float(score),
                "model": "finbert"
            }
        elif "negative" in label:
            return {
                "positive": 0.0,
                "negative": float(score),
                "neutral": max(0.0, 1.0 - score),
                "compound": float(-score),
                "model": "finbert"
            }
        else:  # neutral or unknown
            return self._get_neutral_sentiment()

    def _fallback_sentiment_analysis(self, processed_text: str) -> Dict[str, float]:
        """Perform sentiment analysis using fallback methods"""
        sentiment_results = {}

        # VADER sentiment if available
        if NLTK_AVAILABLE and hasattr(self, 'vader'):
            try:
                vader_scores = self.vader.polarity_scores(processed_text)
                sentiment_results.update({
                    "positive": float(vader_scores["pos"]),
                    "negative": float(vader_scores["neg"]),
                    "neutral": float(vader_scores["neu"]),
                    "compound": float(vader_scores["compound"]),
                    "model": "vader"
                })
            except Exception as e:
                logger.warning(f"VADER analysis failed: {e}")

        # TextBlob sentiment if available
        if TEXTBLOB_AVAILABLE and not sentiment_results:
            try:
                blob = TextBlob(processed_text)
                blob_polarity = blob.sentiment.polarity
                blob_subjectivity = blob.sentiment.subjectivity

                # Convert TextBlob polarity to our format
                if blob_polarity > 0:
                    positive = abs(blob_polarity)
                    negative = 0.0
                else:
                    positive = 0.0
                    negative = abs(blob_polarity)

                sentiment_results.update({
                    "positive": positive,
                    "negative": negative,
                    "neutral": max(0.0, 1.0 - positive - negative),
                    "compound": blob_polarity,
                    "blob_polarity": blob_polarity,
                    "blob_subjectivity": blob_subjectivity,
                    "model": "textblob"
                })
            except Exception as e:
                logger.warning(f"TextBlob analysis failed: {e}")

        return sentiment_results

    def _get_neutral_sentiment(self) -> Dict[str, float]:
        """Return neutral sentiment result"""
        return {
            "positive": 0.0,
            "negative": 0.0,
            "neutral": 1.0,
            "compound": 0.0,
            "model": "neutral"
        }


    def from_news_data(self, news_items: List[Dict], dates: pd.DatetimeIndex,
                       text_field: str = "text") -> pd.DataFrame:
        """Analyze sentiment from generic news data with better text extraction"""

        sentiment_data = []
        dates_list = dates.tolist() if hasattr(dates, 'tolist') else list(dates)

        for current_date in dates_list:
            date_str = current_date.strftime('%Y-%m-%d') if hasattr(current_date, 'strftime') else str(current_date)

            # Collect news for this date
            day_news = []
            for news_item in news_items:
                try:
                    # Flexible date extraction
                    publish_time = self._extract_publish_time(news_item)
                    if not publish_time:
                        continue

                    # Check if news item is from this date
                    if hasattr(publish_time, 'date') and hasattr(current_date, 'date'):
                        is_same_date = publish_time.date() == current_date.date()
                    else:
                        # Fallback for string dates
                        is_same_date = str(publish_time)[:10] == str(current_date)[:10]

                    if is_same_date:
                        text = self._extract_news_text(news_item, text_field)
                        if text and len(text.strip()) > 20:  # Minimum text length
                            day_news.append(text)

                except Exception as e:
                    logger.debug(f"Error processing news item: {e}")
                    continue

            if not day_news:
                # No news for this day
                sentiment_data.append({
                    "date": current_date,
                    "sent_pos": 0.0,
                    "sent_neg": 0.0,
                    "sent_neu": 1.0,
                    "sent_compound": 0.0,
                    "news_count": 0,
                    "avg_confidence": 0.0
                })
                continue

            # Analyze all news for the day
            day_sentiments = []
            confidence_scores = []

            for news_text in day_news:
                try:
                    sentiment = self.analyze_sentiment(news_text)
                    day_sentiments.append(sentiment)

                    # Calculate confidence from the strongest sentiment (positive or negative)
                    pos = sentiment.get("positive", 0)
                    neg = sentiment.get("negative", 0)
                    confidence = max(pos, neg)
                    confidence_scores.append(confidence)

                except Exception as e:
                    logger.debug(f"Sentiment analysis failed for text: {e}")
                    continue

            # If all sentiment analyses failed, use neutral
            if not day_sentiments:
                sentiment_data.append({
                    "date": current_date,
                    "sent_pos": 0.0,
                    "sent_neg": 0.0,
                    "sent_neu": 1.0,
                    "sent_compound": 0.0,
                    "news_count": len(day_news),
                    "avg_confidence": 0.0
                })
                continue

            # Aggregate daily sentiment (weighted by confidence)
            aggregated = self._aggregate_sentiments(day_sentiments, confidence_scores)
            aggregated.update({
                "date": current_date,
                "news_count": len(day_news),
                "avg_confidence": np.mean(confidence_scores) if confidence_scores else 0.0
            })

            sentiment_data.append(aggregated)

        # Create DataFrame and ensure proper indexing
        df = self._create_sentiment_dataframe(sentiment_data, dates)
        return df



    def _extract_publish_time(self, news_item: Dict) -> Optional[datetime]:
        """Extract publish time from news item with multiple field support"""
        time_fields = ['publishedAt', 'publish_time', 'timestamp', 'date', 'time', 'datetime']

        for field in time_fields:
            if field in news_item and news_item[field]:
                try:
                    if isinstance(news_item[field], (int, float)):
                        # Unix timestamp
                        return datetime.fromtimestamp(news_item[field])
                    elif isinstance(news_item[field], str):
                        # String date - try multiple formats
                        for fmt in ['%Y-%m-%dT%H:%M:%S', '%Y-%m-%d %H:%M:%S',
                                    '%Y-%m-%d', '%d/%m/%Y', '%m/%d/%Y']:
                            try:
                                return datetime.strptime(news_item[field], fmt)
                            except ValueError:
                                continue
                    elif isinstance(news_item[field], datetime):
                        return news_item[field]
                except Exception:
                    continue
        return None

    def _extract_news_text(self, news_item: Dict, text_field: str) -> str:
        """Extract text from news item with better content selection"""
        text_parts = []

        # Try specified field first
        if text_field in news_item and news_item[text_field]:
            text = str(news_item[text_field])
            if text.strip():
                text_parts.append(text)

        # Fallback to common field names
        text_fields = ['title', 'summary', 'content', 'description', 'text', 'body', 'headline']
        for field in text_fields:
            if field in news_item and news_item[field] and field != text_field:
                text = str(news_item[field])
                if text.strip():
                    text_parts.append(text)

        # Combine all available text
        combined_text = ". ".join(text_parts)

        # Clean up the text
        if combined_text:
            # Remove extra whitespace and normalize
            combined_text = ' '.join(combined_text.split())
            # Ensure minimum length
            if len(combined_text) < 20:
                return ""

        return combined_text

    def _aggregate_sentiments(self, sentiments: List[Dict], confidences: List[float]) -> Dict[str, float]:
        """Aggregate multiple sentiment scores"""
        if not sentiments or not confidences:
            return self._get_neutral_sentiment()

        total_pos = 0.0
        total_neg = 0.0
        total_compound = 0.0
        total_weight = 0.0

        for sentiment, confidence in zip(sentiments, confidences):
            weight = confidence if confidence > 0 else 0.1  # Minimum weight
            total_pos += sentiment.get("positive", 0) * weight
            total_neg += sentiment.get("negative", 0) * weight
            total_compound += sentiment.get("compound", 0) * weight
            total_weight += weight

        if total_weight > 0:
            avg_pos = total_pos / total_weight
            avg_neg = total_neg / total_weight
            avg_compound = total_compound / total_weight
            avg_neu = max(0.0, 1.0 - avg_pos - avg_neg)
        else:
            avg_pos, avg_neg, avg_compound, avg_neu = 0.0, 0.0, 0.0, 1.0

        return {
            "sent_pos": avg_pos,
            "sent_neg": avg_neg,
            "sent_neu": avg_neu,
            "sent_compound": avg_compound
        }

    def _create_sentiment_dataframe(self, sentiment_data: List[Dict], dates: pd.DatetimeIndex) -> pd.DataFrame:
        """Create sentiment DataFrame with proper indexing"""
        if not sentiment_data:
            return pd.DataFrame()

        df = pd.DataFrame(sentiment_data)
        if df.empty:
            return df

        # Set date as index
        if "date" in df.columns:
            df.set_index("date", inplace=True)

        # Ensure we have all dates in the index
        try:
            df = df.reindex(dates, fill_value=0.0)
        except Exception as e:
            logger.warning(f"Could not reindex sentiment data: {e}")
            return df

        # Fill missing values appropriately
        sentiment_cols = ["sent_pos", "sent_neg", "sent_neu", "sent_compound"]
        for col in sentiment_cols:
            if col in df.columns:
                df[col] = df[col].fillna(0.0)

        if "sent_neu" in df.columns:
            df["sent_neu"] = df["sent_neu"].fillna(1.0)

        df["news_count"] = df["news_count"].fillna(0)
        df["avg_confidence"] = df["avg_confidence"].fillna(0.0)

        return df

    def get_sentiment_timeseries(self, sentiment_df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
        """Create smoothed sentiment time series with moving averages"""
        if sentiment_df.empty:
            return sentiment_df

        result_df = sentiment_df.copy()

        # Create smoothed versions only for numeric columns
        numeric_cols = result_df.select_dtypes(include=[np.number]).columns
        sentiment_cols = [col for col in numeric_cols if col.startswith('sent_')]

        for col in sentiment_cols:
            try:
                result_df[f"{col}_ma{window}"] = result_df[col].rolling(window=window, min_periods=1).mean()
                result_df[f"{col}_ema{window}"] = result_df[col].ewm(span=window, min_periods=1).mean()
            except Exception as e:
                logger.warning(f"Could not create moving average for {col}: {e}")

        # Create sentiment momentum if compound exists
        if "sent_compound" in result_df.columns:
            try:
                result_df["sent_momentum"] = result_df["sent_compound"].diff(window)
            except Exception as e:
                logger.warning(f"Could not create sentiment momentum: {e}")

        return result_df.fillna(0.0)

    # Backward compatibility methods
    def from_yfinance_news(self, ticker_news: List[Dict], dates: pd.DatetimeIndex) -> pd.DataFrame:
        """Compatibility method for Yahoo Finance news format"""
        return self.from_news_data(ticker_news, dates, text_field="summary")

    def from_news_api(self, news_articles: List[Dict], dates: pd.DatetimeIndex) -> pd.DataFrame:
        """Compatibility method for generic news API format"""
        return self.from_news_data(news_articles, dates, text_field="description")