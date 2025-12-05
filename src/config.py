from pydantic_settings import BaseSettings


class Config(BaseSettings):
    APP_NAME: str = "Market Mind"
    DEBUG: bool = False
    VERSION: str = "v1"
    DESCRIPTION: str = "Comprehensive News Intelligence Platform with Multi-Agent Orchestration"

    # Embedding model configuration
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"  # Fast, 384 dimensions
    EMBEDDING_DIMENSION: int  = 384
    # Alternative: "sentence-transformers/paraphrase-multilingual-mpnet-base-v2" for better quality

    # Similarity thresholds
    TITLE_SIMILARITY_THRESHOLD: float = 0.85  # High threshold for titles
    CONTENT_SIMILARITY_THRESHOLD: float = 0.75  # Medium-high for content
    COMBINED_SIMILARITY_THRESHOLD: float = 0.80  # Combined weighted score
    EMBEDDING_SIMILARITY_THRESHOLD: float = 0.85 # For vector embeddings
    TIME_WINDOW_HOURS: int = 48  # Only compare articles within 48 hours

    # Weighting for combined similarity
    TITLE_WEIGHT: float = 0.3
    CONTENT_WEIGHT: float = 0.5
    METADATA_WEIGHT: float = 0.2

    # ChromaDB configuration
    CHROMA_HOST: str = "localhost"  # change to container host (e.g. "chroma-db" when using docker network)
    CHROMA_PORT: int = 8000  # change to container port published by Docker
    CHROMA_COLLECTION_NAME: str = "news_articles"

    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_DB: str = "app_db"
    POSTGRES_USER: str = "admin"
    POSTGRES_PASSWORD: str = "adminpassword"

    # Query Configuration
    LLM_API_KEY: str = "your-openai-api-key"
    DEFAULT_LIMIT: int = 20
    MAX_RESULTS: int = 100
    SIMILARITY_THRESHOLD: float = 0.7


    def get_postgres_conn_string(self) -> str:
        """Get PostgreSQL connection URI (percent-encodes user/password)."""
        from urllib.parse import quote_plus

        user = quote_plus(self.POSTGRES_USER)
        password = quote_plus(self.POSTGRES_PASSWORD)
        host = self.POSTGRES_HOST
        port = self.POSTGRES_PORT
        db = self.POSTGRES_DB

        return f"postgresql://{user}:{password}@{host}:{port}/{db}"


config = Config()