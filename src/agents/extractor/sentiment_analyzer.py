from typing import Optional

from transformers import pipeline

from src.schema.extractor_schema import SentimentPolarity
from src.utils.logger import Logger


class SentimentAnalyzer:
    """
    Analyzes sentiment to determine impact polarity
    """

    def __init__(self):
        self.logger = Logger(__name__).get_logger()
        self.logger.info("Initializing Sentiment Analyzer")

        try:
            self.sentiment_pipeline = pipeline(
                "text-classification",
                model="distilbert-base-uncased-finetuned-sst-2-english"
            )
            self.logger.info("Loaded sentiment analysis model")
        except Exception as e:
            self.logger.error(f"Could not load sentiment model: {e}")
            self.sentiment_pipeline = None

        # Sentiment keywords
        self.positive_keywords = [
            'profit', 'growth', 'increase', 'rise', 'gain', 'up', 'higher',
            'dividend', 'buyback', 'upgrade', 'expansion', 'launch', 'win',
            'approval', 'success', 'strong', 'positive', 'boost'
        ]

        self.negative_keywords = [
            'loss', 'decline', 'decrease', 'fall', 'drop', 'down', 'lower',
            'default', 'downgrade', 'closure', 'layoff', 'penalty', 'fine',
            'investigation', 'weak', 'negative', 'concern', 'risk'
        ]

    def analyze(self, text: str) -> SentimentPolarity:
        """
        Analyze sentiment of text
        """
        # Method 1: ML model
        ml_sentiment = self._analyze_with_model(text)

        # Method 2: Keyword-based
        keyword_sentiment = self._analyze_with_keywords(text)

        # Combine both methods
        if ml_sentiment and keyword_sentiment:
            # If both agree, return that
            if ml_sentiment == keyword_sentiment:
                return ml_sentiment
            # If disagree, use model prediction
            return ml_sentiment

        return keyword_sentiment or SentimentPolarity.NEUTRAL

    def _analyze_with_model(self, text: str) -> Optional[SentimentPolarity]:
        """Analyze using ML model"""
        if not self.sentiment_pipeline:
            return None

        try:
            result = self.sentiment_pipeline(text)[0]

            if result['label'] == 'POSITIVE' and result['score'] > 0.7:
                return SentimentPolarity.POSITIVE
            elif result['label'] == 'NEGATIVE' and result['score'] > 0.7:
                return SentimentPolarity.NEGATIVE
            else:
                return SentimentPolarity.NEUTRAL

        except Exception as e:
            return None

    def _analyze_with_keywords(self, text: str) -> SentimentPolarity:
        """Analyze using keyword matching"""
        text_lower = text.lower()

        positive_count = sum(1 for kw in self.positive_keywords if kw in text_lower)
        negative_count = sum(1 for kw in self.negative_keywords if kw in text_lower)

        if positive_count > negative_count:
            return SentimentPolarity.POSITIVE
        elif negative_count > positive_count:
            return SentimentPolarity.NEGATIVE
        elif positive_count > 0 and negative_count > 0:
            return SentimentPolarity.MIXED
        else:
            return SentimentPolarity.NEUTRAL
