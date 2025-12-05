from typing import List, Dict, Any, Optional
import hashlib
from datetime import datetime
import json

from langchain_core.messages import AIMessage

from src.utils.llm import get_chat_model
from src.utils.logger import Logger


class ArticleConsolidator:
    """
    Consolidates duplicate articles using LLM to create comprehensive,
    multi-perspective synthesis
    """

    def __init__(
            self,
            max_articles_per_consolidation: int = 10,
            enable_fact_extraction: bool = True
    ):
        self.llm_client = get_chat_model()
        self.max_articles = max_articles_per_consolidation
        self.enable_fact_extraction = enable_fact_extraction
        self.logger = Logger(__name__).get_logger()

    def consolidate_cluster(
            self,
            cluster: List[Dict[str, Any]],
            consolidation_strategy: str = "comprehensive"
    ) -> Dict[str, Any]:
        """
        Consolidate cluster using LLM synthesis

        Args:
            cluster: List of duplicate articles
            consolidation_strategy:
                - "comprehensive": Include all perspectives and details
                - "balanced": Equal weight to all sources
                - "factual": Focus on verifiable facts, minimize opinion
                - "chronological": Organize by timeline of events
        """
        if len(cluster) == 1:
            return cluster[0]

        self.logger.info(f"Consolidating {len(cluster)} articles using LLM")

        # Prepare articles for LLM processing
        prepared_articles = self._prepare_articles_for_llm(cluster)

        # Generate consolidated content using LLM
        consolidated_content = self._generate_consolidated_content(
            prepared_articles,
            consolidation_strategy
        )

        # Extract structured information
        if self.enable_fact_extraction:
            facts = self._extract_key_facts(prepared_articles)
            consolidated_content['key_facts'] = facts

        # Build final consolidated article
        consolidated_article = self._build_consolidated_article(
            cluster,
            consolidated_content
        )

        return consolidated_article

    def _prepare_articles_for_llm(
            self,
            cluster: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Prepare and rank articles for LLM processing
        Limits to max_articles to stay within context limits
        """
        # Score articles by quality indicators
        scored_articles = []
        for article in cluster:
            score = self._calculate_article_quality_score(article)
            scored_articles.append({
                'article': article,
                'score': score
            })

        # Sort by score and take top N
        scored_articles.sort(key=lambda x: x['score'], reverse=True)
        top_articles = scored_articles[:self.max_articles]

        # Extract essential information
        prepared = []
        for idx, item in enumerate(top_articles, 1):
            article = item['article']
            prepared.append({
                'source_id': idx,
                'source_name': article.get('source', {}).get('name', 'Unknown'),
                'title': article.get('title', ''),
                'content': article.get('content', ''),
                'description': article.get('description', ''),
                'published_date': article.get('published_date', ''),
                'authors': article.get('authors', []),
                'url': article.get('url', '')
            })

        return prepared

    def _calculate_article_quality_score(
            self,
            article: Dict[str, Any]
    ) -> float:
        """Calculate quality score for article prioritization"""
        score = 0.0

        # Content length (longer is generally better, up to a point)
        content_len = len(article.get('content', ''))
        score += min(content_len / 1000, 10.0)

        # Has description
        if article.get('description'):
            score += 2.0

        # Has authors
        if article.get('authors'):
            score += 1.5

        # Word count metadata
        word_count = article.get('metadata', {}).get('word_count', 0)
        score += min(word_count / 200, 5.0)

        # Source reputation (if available)
        source_name = article.get('source', {}).get('name', '').lower()
        reputable_sources = ['reuters', 'ap', 'bbc', 'nyt', 'wsj', 'ft']
        if any(src in source_name for src in reputable_sources):
            score += 3.0

        # Recency (more recent articles may have updates)
        pub_date = article.get('published_date')
        if pub_date:
            try:
                days_old = (datetime.now() - datetime.fromisoformat(pub_date)).days
                score += max(0, int(5.0 - (days_old * 0.1)))
            except:
                pass

        return score

    def _generate_consolidated_content(
            self,
            articles: List[Dict[str, Any]],
            strategy: str
    ) -> Dict[str, Any]:
        """Use LLM to generate consolidated article content"""

        # Build comprehensive prompt
        prompt = self._build_consolidation_prompt(articles, strategy)

        # Call LLM
        response = self._call_llm(prompt)

        # Parse LLM response
        consolidated = json.loads(response.content)

        return consolidated

    def _build_consolidation_prompt(
            self,
            articles: List[Dict[str, Any]],
            strategy: str
    ) -> str:
        """Build detailed prompt for LLM consolidation"""

        strategy_instructions = {
            "comprehensive": """Create a comprehensive article that:
                - Includes ALL significant details from all sources
                - Presents different perspectives and interpretations
                - Maintains chronological coherence
                - Highlights areas of agreement and disagreement
                - Provides the most complete picture of the story""",

            "balanced": """Create a balanced article that:
                - Gives equal consideration to all source perspectives
                - Avoids favoring any particular source
                - Clearly attributes different viewpoints
                - Presents facts objectively
                - Notes conflicting information""",

            "factual": """Create a fact-focused article that:
                - Prioritizes verifiable facts over opinions
                - Clearly separates facts from speculation
                - Includes specific data, quotes, and evidence
                - Minimizes editorial commentary
                - Notes what is confirmed vs. alleged""",

            "chronological": """Create a chronologically-organized article that:
                - Presents events in timeline order
                - Tracks how the story developed
                - Shows how information emerged over time
                - Includes timestamps where relevant
                - Explains the evolution of understanding"""
        }

        articles_text = self._format_articles_for_prompt(articles)

        prompt = f"""You are consolidating multiple news articles covering the same story into a single, comprehensive article.

            STRATEGY: {strategy.upper()}
            {strategy_instructions.get(strategy, strategy_instructions["comprehensive"])}
            
            SOURCE ARTICLES:
            {articles_text}
            
            Please create a consolidated article with the following structure:
            
            1. TITLE: A clear, informative title that captures the essence of the story
            
            2. SUMMARY: A 2-3 sentence summary of the key points
            
            3. MAIN CONTENT: The full consolidated article that:
               - Synthesizes information from all sources
               - Maintains journalistic integrity
               - Attributes claims appropriately
               - Avoids redundancy while preserving important details
               - Uses clear, engaging language
               - Organizes information logically
            
            4. KEY POINTS: A bulleted list of 5-7 most important takeaways
            
            5. DIFFERENT PERSPECTIVES: Note any significant differences in how sources covered the story
            
            6. SOURCE ANALYSIS: Brief assessment of source agreement/disagreement
            
            Please format your response as JSON with these fields:
            {{
              "title": "...",
              "summary": "...",
              "content": "...",
              "key_points": [...],
              "perspectives": "...",
              "source_analysis": "..."
            }}
            
            Be thorough but concise. Aim for 800-1200 words in the main content."""

        return prompt

    def _format_articles_for_prompt(
            self,
            articles: List[Dict[str, Any]]
    ) -> str:
        """Format articles for inclusion in LLM prompt"""
        formatted = []

        for article in articles:
            formatted.append(f"""
            ─────────────────────────────────────
            SOURCE {article['source_id']}: {article['source_name']}
            Published: {article['published_date']}
            Authors: {', '.join(article['authors']) if article['authors'] else 'Not specified'}
            
            TITLE: {article['title']}
            
            DESCRIPTION: {article['description']}
            
            CONTENT:
            {article['content'][:3000]}{'...' if len(article['content']) > 3000 else ''}
            ─────────────────────────────────────
            """)

        return "\n".join(formatted)

    def _call_llm(self, prompt: str) -> AIMessage | None:
        """
        Call LLM API - adapt this to your specific LLM client
        """
        # Example for OpenAI
        try:
            response = self.llm_client.invoke(prompt)
            return response

        except Exception as e:
            self.logger.error(f" LLM API error: {e}")
            return None

    def _extract_key_facts(
            self,
            articles: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Extract and verify key facts across articles"""

        articles_summary = "\n\n".join([
            f"Source {art['source_id']}: {art['content'][:1000]}"
            for art in articles[:5]  # Limit to avoid token limits
        ])

        prompt = f"""Extract the key factual claims from these articles. For each fact, indicate:
            1. The fact itself
            2. Which sources mention it (by source_id)
            3. Confidence level (verified by multiple sources / single source / disputed)
            
            Articles:
            {articles_summary}
            
            Return as JSON array:
            [
              {{
                "fact": "...",
                "sources": [1, 2, 3],
                "confidence": "verified|single|disputed",
                "details": "..."
              }}
            ]
        """

        try:
            response = self._call_llm(prompt)
            facts = json.loads(response.content)
            return facts
        except:
            return []

    def _build_consolidated_article(
            self,
            original_cluster: List[Dict[str, Any]],
            consolidated_content: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Build final consolidated article with all metadata"""

        # Generate unique ID
        consolidated_id = hashlib.sha256(
            f"consolidated_{datetime.now().isoformat()}_{len(original_cluster)}".encode()
        ).hexdigest()[:16]

        # Collect metadata from all sources
        all_sources = list(set([
            art.get('source', {}).get('name', 'Unknown')
            for art in original_cluster
        ]))

        all_authors = []
        for article in original_cluster:
            all_authors.extend(article.get('authors', []))
        all_authors = list(set(filter(None, all_authors)))

        all_tags = []
        all_categories = []
        for article in original_cluster:
            all_tags.extend(article.get('tags', []))
            all_categories.extend(article.get('categories', []))

        # Get earliest and latest publish dates
        dates = [
            art.get('published_date', '')
            for art in original_cluster
            if art.get('published_date')
        ]
        earliest_date = min(dates) if dates else None
        latest_date = max(dates) if dates else None

        # Build consolidated article
        consolidated = {
            'article_id': consolidated_id,
            'title': consolidated_content.get('title', 'Consolidated Article'),
            'description': consolidated_content.get('summary', ''),
            'content': consolidated_content.get('content', ''),
            'key_points': consolidated_content.get('key_points', []),
            'perspectives_analysis': consolidated_content.get('perspectives', ''),
            'source_analysis': consolidated_content.get('source_analysis', ''),
            'authors': all_authors,
            'tags': list(set(all_tags)),
            'categories': list(set(all_categories)),
            'published_date': earliest_date,
            'last_updated': latest_date,
            'consolidation_metadata': {
                'is_consolidated': True,
                'consolidation_method': 'llm_synthesis',
                'original_article_count': len(original_cluster),
                'sources': all_sources,
                'source_urls': [art.get('url', '') for art in original_cluster],
                'original_publish_dates': dates,
                'consolidated_at': datetime.now().isoformat(),
                'model_used': self.llm_client.model_name if hasattr(self.llm_client, 'model_name') else 'unknown',
                'original_article_ids': [art.get('article_id', '') for art in original_cluster]
            }
        }

        # Add fact extraction if enabled
        if self.enable_fact_extraction and consolidated_content.get('key_facts'):
            consolidated['verified_facts'] = consolidated_content['key_facts']

        return consolidated

    def consolidate_multiple_clusters(
            self,
            clusters: List[List[Dict[str, Any]]],
            parallel: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Consolidate multiple clusters
        Can be parallelized for efficiency
        """
        consolidated_articles = []

        for idx, cluster in enumerate(clusters, 1):
            self.logger.info(f"Processing cluster {idx}/{len(clusters)}")

            try:
                consolidated = self.consolidate_cluster(cluster)
                consolidated_articles.append(consolidated)
            except Exception as e:
                self.logger.error(f"Error consolidating cluster {idx}: {e}")
                # Fallback to simple consolidation
                consolidated_articles.append(self._simple_fallback_consolidation(cluster))

        return consolidated_articles

    def _simple_fallback_consolidation(
            self,
            cluster: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Fallback consolidation if LLM fails"""
        # Use the longest article as base
        primary = max(cluster, key=lambda x: len(x.get('content', '')))

        primary['consolidation_metadata'] = {
            'is_consolidated': True,
            'consolidation_method': 'simple_fallback',
            'original_article_count': len(cluster)
        }

        return primary
