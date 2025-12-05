from bs4 import BeautifulSoup
from dateutil import parser as date_parser
import datetime
import hashlib
import time
from typing import Any
from urllib.parse import urlparse


class DateUtility:
    """Utilities for date handling"""

    @staticmethod
    def normalize_date(date_obj: Any) -> str:
        """Normalize various date formats to ISO 8601"""
        if not date_obj:
            return DateUtility.current_utc_iso()

        try:
            if isinstance(date_obj, str):
                dt = date_parser.parse(date_obj)
            elif hasattr(date_obj, 'timetuple'):
                dt = datetime.datetime(*date_obj[:6])
            else:
                return DateUtility.current_utc_iso()

            return dt.isoformat() + 'Z'
        except:
            return DateUtility.current_utc_iso()

    @staticmethod
    def current_utc_iso() -> str:
        """Get current UTC time in ISO format"""
        return datetime.datetime.now(datetime.timezone.utc).isoformat() + 'Z'

    @staticmethod
    def timestamp_filename() -> str:
        """Generate timestamp for filenames"""
        return datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S')


class TextUtility:
    """Utilities for text processing"""

    @staticmethod
    def extract_from_html(html_content: str) -> str:
        """Extract plain text from HTML content"""
        try:
            soup = BeautifulSoup(html_content, 'html.parser')
            return soup.get_text(separator=' ', strip=True)
        except:
            return html_content

    @staticmethod
    def calculate_reading_time(text: str, words_per_minute: int = 200) -> int:
        """Calculate estimated reading time in minutes"""
        word_count = len(text.split())
        return max(1, round(word_count / words_per_minute))


class URLUtility:
    """Utilities for URL processing"""

    @staticmethod
    def extract_domain(url: str) -> str:
        """Extract domain from URL"""
        try:
            parsed = urlparse(url)
            return parsed.netloc.replace('www.', '')
        except:
            return "unknown"

    @staticmethod
    def generate_article_id(url: str, title: str) -> str:
        """Generate a unique ID for an article"""
        content = f"{url}:{title}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]


class DataSanitizer:
    """Sanitizes non-serializable objects for state persistence"""

    @staticmethod
    def sanitize(obj: Any) -> Any:
        """Recursively convert non-serializable objects to primitives"""
        # Handle struct_time
        if isinstance(obj, time.struct_time):
            try:
                dt = datetime.datetime(*obj[:6])
                return dt.isoformat()
            except Exception:
                return str(obj)

        # Primitive types
        if obj is None or isinstance(obj, (str, int, float, bool)):
            return obj

        # Bytes
        if isinstance(obj, (bytes, bytearray)):
            try:
                return obj.decode('utf-8')
            except Exception:
                return str(obj)

        # Mapping-like objects
        if isinstance(obj, dict) or hasattr(obj, 'items'):
            try:
                items = list(obj.items())
            except Exception:
                return str(obj)

            return {str(k): DataSanitizer.sanitize(v) for k, v in items}

        # Lists/tuples
        if isinstance(obj, (list, tuple, set)):
            return [DataSanitizer.sanitize(x) for x in obj]

        # Fallback
        try:
            return str(obj)
        except Exception:
            return None