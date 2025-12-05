from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from src.config import config
from src.schema.postgres_schema import Article
from src.utils.logger import Logger


class ChromaDBManager:
    """Manages ChromaDB vector operations"""

    def __init__(self):
        self.logger = Logger(__name__).get_logger()

        # Initialize embedding model
        self.embedding_model = SentenceTransformer(config.EMBEDDING_MODEL)
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()

        # Initialize ChromaDB client
        self.client = chromadb.HttpClient(
            host=config.CHROMA_HOST,
            port=config.CHROMA_PORT
        )

        # Create or get collection
        try:
            self.collection = self.client.get_collection(
                name=config.CHROMA_COLLECTION_NAME
            )
            self.logger.info(f"Loaded existing ChromaDB collection")
        except:
            self.collection = self.client.create_collection(
                name=config.CHROMA_COLLECTION_NAME,
                metadata={"description": "News articles vector embeddings"}
            )
            self.logger.info(f"Created new ChromaDB collection")

    def embed_text(self, text: str) -> List[float]:
        """Generate embedding for text"""
        if not text or not text.strip():
            return [0.0] * self.embedding_dim

        embedding = self.embedding_model.encode(
            text,
            convert_to_tensor=False,
            normalize_embeddings=True
        )
        return embedding.tolist()

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for batch of texts"""
        embeddings = self.embedding_model.encode(
            texts,
            convert_to_tensor=False,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 100,
            batch_size=32
        )
        return embeddings.tolist()

    def add_article(self, article: Article, metadata: Optional[Dict[str, Any]] = None) -> bool:
        """Add article to vector store"""
        try:
            searchable_text = article.get_searchable_text()
            embedding = self.embed_text(searchable_text)

            metadata = {
                'title': article.title[:500],
                'source_name': article.source_name,
                'source_domain': article.source_domain,
                'published_date': article.published_date,
                'categories': ','.join(article.categories),
                'tags': ','.join(article.tags),
                'url': article.url,
                **(metadata or {})
            }

            self.collection.add(
                ids=[article.article_id],
                embeddings=[embedding],
                documents=[searchable_text[:1000]],
                metadatas=[metadata]
            )
            return True
        except Exception as e:
            self.logger.error(f"Failed to add article to ChromaDB: {str(e)}")
            return False

    def add_articles_batch(self, articles: List[Article], metadata: Optional[Dict[str, Any]] = None) -> int:
        """Add multiple articles efficiently"""
        if not articles:
            return 0

        try:
            ids = [art.article_id for art in articles]
            texts = [art.get_searchable_text() for art in articles]
            embeddings = self.embed_batch(texts)

            documents = [text[:1000] for text in texts]
            metadatas = [
                {
                    'title': art.title[:500],
                    'source_name': art.source_name,
                    'source_domain': art.source_domain,
                    'published_date': art.published_date,
                    'categories': ','.join(art.categories),
                    'tags': ','.join(art.tags),
                    'url': art.url,
                    **(metadata or {})
                }
                for art in articles
            ]

            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas
            )

            return len(articles)
        except Exception as e:
            self.logger.error(f"Batch add to ChromaDB failed: {str(e)}")
            return 0

    def get_by_id(self, article_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve article by ID"""
        results = self.collection.get(
            ids=[article_id],
            include=['documents', 'metadatas']
        )

        if results['ids']:
            return {
                'article_id': results['ids'][0],
                'metadata': results['metadatas'][0],
                'snippet': results['documents'][0]
            }
        return None

    def semantic_search(
            self,
            query: str,
            n_results: int = 20,
            filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Semantic search using vector similarity"""
        query_embedding = self.embed_text(query)

        # Build where clause for filters
        where = {}
        if filters:
            if 'source' in filters and filters['source']:
                where['source_name'] = filters['source']
            if 'categories' in filters and filters['categories']:
                # ChromaDB uses $contains for string matching
                where['categories'] = {"$contains": filters['categories'][0]}

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where if where else None,
            include=['documents', 'metadatas', 'distances']
        )

        search_results = []
        if results['ids'] and results['ids'][0]:
            for i, article_id in enumerate(results['ids'][0]):
                search_results.append({
                    'article_id': article_id,
                    'distance': results['distances'][0][i],
                    'similarity': 1 - results['distances'][0][i],
                    'metadata': results['metadatas'][0][i],
                    'snippet': results['documents'][0][i]
                })

        return search_results

    def upsert_article(self, article: Article, metadata: Optional[Dict[str, Any]] = None) -> bool:
        """Upsert article in vector store"""
        try:
            searchable_text = article.get_searchable_text()
            embedding = self.embed_text(searchable_text)

            metadata = {
                'title': article.title[:500],
                'source_name': article.source_name,
                'source_domain': article.source_domain,
                'published_date': article.published_date,
                'categories': ','.join(article.categories),
                'tags': ','.join(article.tags),
                'url': article.url,
                **(metadata or {})
            }

            self.collection.upsert(
                ids=[article.article_id],
                embeddings=[embedding],
                documents=[searchable_text[:1000]],
                metadatas=[metadata]
            )
            return True
        except Exception as e:
            self.logger.error(f"Failed to upsert article in ChromaDB: {str(e)}")
            return False

    def get_collection_stats(self) -> Dict[str, Any]:
        """Get collection statistics"""
        count = self.collection.count()
        return {
            'total_embeddings': count,
            'embedding_dimension': self.embedding_dim,
            'model': config.EMBEDDING_MODEL
        }

    def clear_collection(self):
        """Clear all data from collection"""
        try:
            self.client.delete_collection(name=config.CHROMA_COLLECTION_NAME)
            self.collection = self.client.create_collection(
                name=config.CHROMA_COLLECTION_NAME,
                metadata={"description": "News articles vector embeddings"}
            )
            self.logger.info("ChromaDB collection cleared")
        except Exception as e:
            self.logger.error(f"Failed to clear ChromaDB: {str(e)}")
