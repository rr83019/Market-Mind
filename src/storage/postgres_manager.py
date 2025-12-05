from typing import List, Optional, Dict, Any, Tuple
import psycopg2
from psycopg2.extras import RealDictCursor, execute_values

from src.schema.postgres_schema import Article
from src.config import config


class PostgreSQLManager:
    """Manages PostgreSQL database operations"""

    def __init__(self):
        self.conn_string = config.get_postgres_conn_string()
        self.conn = None
        self._connect()
        self._initialize_database()

    def _connect(self):
        """Establish database connection"""
        try:
            self.conn = psycopg2.connect(self.conn_string)
            self.conn.autocommit = False
            print("Connected to PostgreSQL")
        except Exception as e:
            print(f"PostgreSQL connection failed: {str(e)}")
            raise

    def _initialize_database(self):
        """Create tables and indexes if they don't exist"""
        print("Initializing PostgreSQL schema")

        with self.conn.cursor() as cur:
            # Enable extensions
            cur.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm;")
            cur.execute("CREATE EXTENSION IF NOT EXISTS btree_gin;")

            # Articles table
            cur.execute("""
                CREATE TABLE IF NOT EXISTS articles (
                    article_id VARCHAR(255) PRIMARY KEY,
                    title TEXT NOT NULL,
                    description TEXT,
                    content TEXT,
                    url TEXT UNIQUE,
                    source_name VARCHAR(255),
                    source_domain VARCHAR(255),
                    authors TEXT[],
                    published_date TIMESTAMP,
                    scraped_date TIMESTAMP,
                    categories TEXT[],
                    tags TEXT[],
                    image_url TEXT,
                    language VARCHAR(10),
                    word_count INTEGER,
                    reading_time_minutes INTEGER,
                    is_duplicate BOOLEAN DEFAULT FALSE,
                    duplicate_cluster_id VARCHAR(255),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    -- Full-text search vector
                    search_vector tsvector
                );
            """)

            # Sources table
            cur.execute("""
                CREATE TABLE IF NOT EXISTS sources (
                    source_id SERIAL PRIMARY KEY,
                    source_name VARCHAR(255) UNIQUE NOT NULL,
                    source_domain VARCHAR(255) UNIQUE NOT NULL,
                    rss_feed_url TEXT,
                    is_active BOOLEAN DEFAULT TRUE,
                    article_count INTEGER DEFAULT 0,
                    last_scraped_at TIMESTAMP,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            # Duplicate clusters table
            cur.execute("""
                CREATE TABLE IF NOT EXISTS duplicate_clusters (
                    cluster_id VARCHAR(255) PRIMARY KEY,
                    article_count INTEGER DEFAULT 0,
                    representative_article_id VARCHAR(255) REFERENCES articles(article_id),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            # Query logs table (for analytics)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS query_logs (
                    query_id SERIAL PRIMARY KEY,
                    query_text TEXT NOT NULL,
                    query_type VARCHAR(50),
                    filters JSONB,
                    result_count INTEGER,
                    execution_time_ms FLOAT,
                    user_id VARCHAR(255),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            # Create indexes
            print("Creating indexes")

            # B-tree indexes for exact matches
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_articles_source 
                ON articles(source_name);
            """)

            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_articles_published_date 
                ON articles(published_date DESC);
            """)

            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_articles_cluster 
                ON articles(duplicate_cluster_id) 
                WHERE duplicate_cluster_id IS NOT NULL;
            """)

            # GIN indexes for array and full-text search
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_articles_categories 
                ON articles USING GIN(categories);
            """)

            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_articles_tags 
                ON articles USING GIN(tags);
            """)

            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_articles_authors 
                ON articles USING GIN(authors);
            """)

            # Full-text search index
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_articles_search_vector 
                ON articles USING GIN(search_vector);
            """)

            # Trigram index for fuzzy search
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_articles_title_trgm 
                ON articles USING GIN(title gin_trgm_ops);
            """)

            # Create trigger to auto-update search_vector
            cur.execute("""
                CREATE OR REPLACE FUNCTION articles_search_vector_trigger() 
                RETURNS TRIGGER AS $$
                BEGIN
                    NEW.search_vector := 
                        setweight(to_tsvector('english', COALESCE(NEW.title, '')), 'A') ||
                        setweight(to_tsvector('english', COALESCE(NEW.description, '')), 'B') ||
                        setweight(to_tsvector('english', COALESCE(NEW.content, '')), 'C');
                    NEW.updated_at := CURRENT_TIMESTAMP;
                    RETURN NEW;
                END;
                $$ LANGUAGE plpgsql;
            """)

            cur.execute("""
                DROP TRIGGER IF EXISTS articles_search_vector_update 
                ON articles;
            """)

            cur.execute("""
                CREATE TRIGGER articles_search_vector_update 
                BEFORE INSERT OR UPDATE ON articles
                FOR EACH ROW EXECUTE FUNCTION articles_search_vector_trigger();
            """)

            self.conn.commit()
            print("PostgreSQL schema initialized")

    def insert_article(self, article: Article) -> bool:
        """Insert a single article"""
        try:
            with self.conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO articles (
                        article_id, title, description, content, url,
                        source_name, source_domain, authors, published_date,
                        scraped_date, categories, tags, image_url, language,
                        word_count, reading_time_minutes, is_duplicate,
                        duplicate_cluster_id
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 
                        %s, %s, %s, %s, %s, %s, %s, %s
                    )
                    ON CONFLICT (article_id) DO UPDATE SET
                        title = EXCLUDED.title,
                        description = EXCLUDED.description,
                        content = EXCLUDED.content,
                        updated_at = CURRENT_TIMESTAMP;
                """, (
                    article.article_id, article.title, article.description,
                    article.content, article.url, article.source_name,
                    article.source_domain, article.authors, article.published_date,
                    article.scraped_date, article.categories, article.tags,
                    article.image_url, article.language, article.word_count,
                    article.reading_time_minutes, article.is_duplicate,
                    article.duplicate_cluster_id
                ))

                self.conn.commit()
                return True
        except Exception as e:
            self.conn.rollback()
            print(f"Failed to insert article: {str(e)}")
            return False

    def insert_articles_batch(self, articles: List[Article]) -> int:
        """Insert multiple articles efficiently"""
        if not articles:
            return 0

        try:
            with self.conn.cursor() as cur:
                # Prepare data for batch insert
                data = [
                    (
                        art.article_id, art.title, art.description, art.content,
                        art.url, art.source_name, art.source_domain, art.authors,
                        art.published_date, art.scraped_date, art.categories,
                        art.tags, art.image_url, art.language, art.word_count,
                        art.reading_time_minutes, art.is_duplicate,
                        art.duplicate_cluster_id
                    )
                    for art in articles
                ]

                execute_values(cur, """
                    INSERT INTO articles (
                        article_id, title, description, content, url,
                        source_name, source_domain, authors, published_date,
                        scraped_date, categories, tags, image_url, language,
                        word_count, reading_time_minutes, is_duplicate,
                        duplicate_cluster_id
                    ) VALUES %s
                    ON CONFLICT (article_id) DO UPDATE SET
                        title = EXCLUDED.title,
                        updated_at = CURRENT_TIMESTAMP;
                """, data)

                self.conn.commit()
                return len(articles)
        except Exception as e:
            self.conn.rollback()
            print(f"Batch insert failed: {str(e)}")
            return 0

    def keyword_search(
            self,
            query: str,
            filters: Optional[Dict[str, Any]] = None,
            limit: int = 20,
            offset: int = 0
    ) -> List[Dict[str, Any]]:
        """Full-text search using PostgreSQL"""
        with self.conn.cursor(cursor_factory=RealDictCursor) as cur:
            # Build query
            where_clauses = ["search_vector @@ plainto_tsquery('english', %s)"]
            params = [query]

            # Add filters
            if filters:
                if 'source' in filters and filters['source']:
                    where_clauses.append("source_name = %s")
                    params.append(filters['source'])

                if 'date_from' in filters and filters['date_from']:
                    where_clauses.append("published_date >= %s")
                    params.append(filters['date_from'])

                if 'date_to' in filters and filters['date_to']:
                    where_clauses.append("published_date <= %s")
                    params.append(filters['date_to'])

                if 'categories' in filters and filters['categories']:
                    where_clauses.append("categories && %s")
                    params.append(filters['categories'])

            where_clause = " AND ".join(where_clauses)
            params.extend([limit, offset])

            cur.execute(f"""
                SELECT 
                    *,
                    ts_rank(search_vector, plainto_tsquery('english', %s)) as rank,
                    ts_headline('english', content, plainto_tsquery('english', %s),
                        'MaxWords=50, MinWords=25') as highlight
                FROM articles
                WHERE {where_clause}
                ORDER BY rank DESC, published_date DESC
                LIMIT %s OFFSET %s;
            """, [query, query] + params)

            return cur.fetchall()

    def structured_query(self, sql: str, params: Tuple = ()) -> List[Dict[str, Any]]:
        """Execute custom SQL query"""
        with self.conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, params)
            return cur.fetchall()

    def get_article_by_id(self, article_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve article by ID"""
        with self.conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("""
                SELECT * FROM articles WHERE article_id = %s;
            """, (article_id,))
            return cur.fetchone()

    def get_statistics(self) -> Dict[str, Any]:
        """Get database statistics"""
        with self.conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("""
                SELECT 
                    COUNT(*) as total_articles,
                    COUNT(DISTINCT source_name) as total_sources,
                    COUNT(DISTINCT duplicate_cluster_id) as total_clusters,
                    COUNT(*) FILTER (WHERE is_duplicate = FALSE) as unique_articles,
                    MIN(published_date) as oldest_article,
                    MAX(published_date) as newest_article
                FROM articles;
            """)
            stats = cur.fetchone()

            # Get top sources
            cur.execute("""
                SELECT source_name, COUNT(*) as count
                FROM articles
                GROUP BY source_name
                ORDER BY count DESC
                LIMIT 10;
            """)
            top_sources = cur.fetchall()

            return {
                **stats,
                'top_sources': top_sources
            }

    def close(self):
        """Close database connection"""
        if self.conn:
            self.conn.close()
            print("PostgreSQL connection closed")
