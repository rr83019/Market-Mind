# News Intelligence Platform

A comprehensive multi-agentic system for intelligent news processing, entity extraction, semantic search, and real-time analytics. Built with LangGraph, FastAPI, PostgreSQL, and ChromaDB.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.0.11-orange.svg)](https://github.com/langchain-ai/langgraph)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 🌟 Features

### **Intelligent Multi-Agent System**
- **6 Specialized Agents**: Each optimized for specific tasks
- **LangGraph Orchestration**: State-driven workflow management
- **Dynamic Planning**: LLM-powered task decomposition
- **Error Recovery**: Automatic retry with exponential backoff

### **Advanced NLP & AI**
- **Entity Extraction**: Great precision using multi-model NER
- **Impact Analysis**: Intelligent stock impact scoring
- **LLM-Driven Queries**: Context-aware semantic search
- **Sentiment Analysis**: Multi-signal sentiment detection

### **Dual Storage Architecture**
- **PostgreSQL**: Structured data with full-text search
- **ChromaDB**: Vector embeddings for semantic retrieval
- **Automatic Sync**: Both databases stay synchronized


---

## 🚀 Quick Start

### **Prerequisites**
- Python 3.11+
- PostgreSQL 15+
- ChromaDB 
- Anthropic API key (for LLM features)

## File Organization

```
src/
├── app.py                    # FastAPI application entry point
├── config.py                 # Global configuration
├── agents/                   # All agent implementations
│   ├── orchestrator/         # Central coordinator
│   │   ├── orchestrator_agent.py
│   │   ├── task_planner.py
│   │   ├── task_executor.py
│   │   ├── workflow_coordinator.py
│   │   └── agent_registry.py
│   ├── ingestion/            # RSS feed processing
│   ├── deduplicate/          # Duplicate detection
│   ├── extractor/            # Entity extraction
│   ├── query/                # Intelligent search
│   └── storage/              # (Note: storage is at src/storage/)
├── storage/                  # Database managers
│   ├── postgres_manager.py
│   └── chromadb_manager.py
├── schema/                   # State and data models
│   ├── orchestrator_schema.py
│   ├── ingestion_schema.py
│   ├── extractor_schema.py
│   ├── query_schema.py
│   └── postgres_schema.py
├── server/
│   └── router.py             # API route definitions
└── utils/
    └── llm.py                # LLM initialization
```


## 💾 Installation

### **Option 1: Local Installation**

#### **Step 1: System Dependencies**

**Ubuntu/Debian:**
```bash
sudo apt-get update
sudo apt-get install -y python3.11 python3-pip postgresql-15
```

**macOS:**
```bash
brew install python@3.11 postgresql@15
```

**Windows:**
- Install Python 3.11 from [python.org](https://www.python.org/downloads/)
- Install PostgreSQL from [postgresql.org](https://www.postgresql.org/download/)

#### **Step 2: Python Dependencies**

```bash
# Create virtual environment
python3.11 -m venv venv
source venv/bin/activate

# Install all packages
pip install -r requirements.txt

# Download NLP models
python -m spacy download en_core_web_lg
```

#### **Step 3: Database Setup**

```bash
# Create PostgreSQL database
createdb news_intelligence

# Run migrations
python -c "
from storage_agent import PostgreSQLManager
pg = PostgreSQLManager()
print('Database initialized successfully')
"
```

#### **Step 4: Environment Configuration**

```bash
# Copy example environment file
cp .env.example .env

# Edit with your values
nano .env
```

**Required Environment Variables:**
```env
# Database
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=news_intelligence
POSTGRES_USER=postgres
POSTGRES_PASSWORD=your_secure_password

# ChromaDB configuration
CHROMA_HOST=localhost
CHROMA_PORT=8000 
CHROMA_COLLECTION_NAME=news_articles
```

### **Option 2: Docker Installation**

```bash
# Build and start all services
docker-compose up -d

# Check logs
docker-compose logs -f api

# Stop services
docker-compose down
```

**Docker Services:**
- API: http://localhost:8200
- PostgreSQL: localhost:5432
- ChromaDB: localhost:8000

---

## ⚙️ Configuration

### **Application Settings**

Edit `config.py` or use environment variables:

```python
# Database Configuration
POSTGRES_HOST = "localhost"          # Database host
POSTGRES_PORT = 5432                 # Database port
POSTGRES_DB = "news_intelligence"    # Database name

# API Configuration
API_PREFIX = "/api/v1"               # API URL prefix
RATE_LIMIT_PER_MINUTE = 60           # Rate limiting

# Agent Configuration
EMBEDDING_MODEL = "all-MiniLM-L6-v2" # Sentence transformer model
SIMILARITY_THRESHOLD = 0.75          # Deduplication threshold
DEFAULT_LIMIT = 20                   # Default query results
```

### **Agent-Specific Configuration**

#### **Ingestion Agent**
```python
# Add custom RSS feeds
CUSTOM_RSS_FEEDS = [
    "https://your-feed-1.com/rss",
    "https://your-feed-2.com/rss"
]
```

#### **Entity Agent**
```python
# Adjust confidence thresholds
ENTITY_CONFIDENCE_THRESHOLD = 0.85   # Minimum entity confidence
STOCK_IMPACT_THRESHOLD = 0.70        # Minimum impact confidence
```

#### **Query Agent**
```python
# Context expansion settings
EXPAND_COMPANY_TO_SECTOR = True      # Include sector news
EXPAND_SECTOR_TO_COMPANIES = True    # Include all sector companies
MAX_CONTEXT_EXPANSION = 5            # Max expanded entities
```

---

## 📖 Usage Examples

### **1. Complete Pipeline Execution**

```python
from orchestrator import OrchestratorAgent

# Initialize orchestrator
orchestrator = OrchestratorAgent()

# Run full pipeline: Ingest → Deduplicate → Extract → Store → Analyze
result = orchestrator.run_pipeline(
    feed_urls=[
        "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
        "https://www.moneycontrol.com/rss/latestnews.xml"
    ]
)

# Check results
print(f"Status: {result['workflow_plan'].status.value}")
print(f"Completed: {result['workflow_plan'].completed_tasks} tasks")
print(f"Articles processed: {len(result.get('articles', []))}")
```

### **2. Intelligent Querying**

```python
from llm_context_query_agent import LLMContextQueryAgent
from storage_agent import StorageQueryAgent

# Initialize agents
storage = StorageQueryAgent()
llm_query = ContextQueryAgent(storage)

# Query with automatic context expansion
results = llm_query.query("Find recent news about HDFC Bank")

# LLM automatically:
# - Identifies "HDFC Bank" as company
# - Expands to include Banking sector news
# - Considers RBI regulatory news
# - Ranks by relevance

for result in results[:5]:
    print(f"• {result['title']}")
    print(f"  Score: {result['fusion_score']:.3f}")
    print(f"  Match: {result['match_info']}")
```

### **3. Entity Extraction & Impact Analysis**

```python
from entity_agent import EntityImpactAgent

# Initialize agent
entity_agent = EntityImpactAgent()

# Process article
result = entity_agent.process_article(
    article_id="article_123",
    title="HDFC Bank announces 15% dividend",
    content="HDFC Bank announced a 15% dividend payout..."
)

# Extract entities
print(f"Companies: {[c.text for c in result.companies]}")
print(f"Sectors: {[s.text for s in result.sectors]}")

# View stock impacts
for impact in result.impacted_stocks:
    print(f"• {impact.symbol} ({impact.company_name})")
    print(f"  Confidence: {impact.confidence:.2f}")
    print(f"  Impact Type: {impact.impact_type.value}")
    print(f"  Sentiment: {impact.sentiment.value}")
```

### **4. Custom Workflows**

```python
# Define custom workflow
orchestrator.execute_custom_workflow(
    description="Fetch banking news, extract entities, and analyze sentiment",
    parameters={
        'ingestion': {
            'feed_urls': ['https://banking-news.com/rss']
        },
        'entity_extraction': {
            'batch_size': 50
        },
        'analytics': {
            'analysis_type': 'sentiment_distribution'
        }
    }
)
```

---

## 🔌 API Documentation

### **Base URL**
```
http://localhost:8000/api/v1
```

### **Key Endpoints**

#### **Health & Status**

```http
GET /api/v1/health
```
Check API health status.


#### **Ingestion**

```http
POST /api/v1/ingestion/ingest
```

#### **Query**

```http
POST /api/v1/query/search?query=<query>
```


**For complete API documentation, visit:**
- Interactive Docs: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

---

## 🤖 Agent Details

### **1. Ingestion Agent**
**Purpose**: Fetch and normalize news articles from RSS feeds

**Features:**
- Multi-source RSS parsing
- HTML content extraction
- Metadata normalization
- Error handling with retry

**Configuration:**
```python
from news_ingestion_agent import run_news_ingestion

result = run_news_ingestion(custom_feeds=['https://feed.com/rss'])
```

### **2. Deduplication Agent**
**Purpose**: Identify and consolidate duplicate articles

**Features:**
- Semantic similarity (vector embeddings)
- Multi-method clustering (Union-Find)
- Confidence scoring (60-100%)
- Article consolidation

**Configuration:**
```python
from deduplication_agent import run_deduplication

result = run_deduplication('articles.json')
```

### **3. Entity Extraction Agent**
**Purpose**: Extract entities and analyze stock impact

**Features:**
- Multi-model NER (spaCy + Transformers)
- Dynamic entity recognition
- Stock impact scoring
- Sentiment analysis

**Configuration:**
```python
from entity_agent import EntityImpactAgent

agent = EntityImpactAgent()
result = agent.process_article(id, title, content)
```

### **4. Storage Agent**
**Purpose**: Manage dual storage (PostgreSQL + ChromaDB)

**Features:**
- Structured data storage
- Vector embedding storage
- Full-text search
- Semantic search

**Configuration:**
```python
from storage_agent import StorageQueryAgent

storage = StorageQueryAgent()
storage.store_articles(articles)
results = storage.query("search query")
```

### **5. LLM Query Agent**
**Purpose**: Context-aware intelligent querying

**Features:**
- LLM-powered intent detection
- Dynamic context expansion
- Query optimization
- Result fusion

**Configuration:**
```python
from llm_context_query_agent import LLMContextQueryAgent

agent = LLMContextQueryAgent(storage)
results = agent.query("natural language query")
```

### **6. Orchestrator Agent**
**Purpose**: Coordinate all agents in workflows

**Features:**
- Task planning
- Dependency management
- Error recovery
- Progress tracking

**Configuration:**
```python
from orchestrator import OrchestratorAgent

orchestrator = OrchestratorAgent()
result = orchestrator.run_pipeline()
```

---

## 🚢 Deployment

### **Production Deployment (Docker)**

```bash
# Build production image
docker build -t news-intelligence-platform:latest .

# Run with docker-compose
docker-compose -f docker-compose.prod.yml up -d

# Scale API servers
docker-compose up -d --scale api=4
```

### **Running Tests**

```bash
# Install test dependencies
pip install pytest pytest-asyncio pytest-cov

# Run all tests
pytest

# Run with coverage
pytest --cov=. --cov-report=html

# Run specific test
pytest tests/test_agents.py::test_ingestion
```

### **Code Quality**

```bash
# Format code
black .

# Lint code
flake8 .

# Type checking
mypy .

# Security check
bandit -r .
```

### **Adding New Agents**

1. Create agent file: `my_new_agent.py`
2. Implement LangGraph workflow
3. Register in orchestrator
4. Add API endpoints in `main.py`
5. Update documentation

---

## 🔧 Troubleshooting

### **Common Issues**

#### **"Connection to PostgreSQL failed"**
```bash
# Check PostgreSQL is running
sudo systemctl status postgresql

# Verify connection
psql -h localhost -U postgres -d news_intelligence

# Check credentials in .env
```

#### **"spaCy model not found"**
```bash
# Download model
python -m spacy download en_core_web_lg

# Verify installation
python -c "import spacy; spacy.load('en_core_web_lg')"
```

### **Performance Issues**

**Slow queries:**
- Check database indexes: `ANALYZE articles;`
- Increase connection pool size
- Enable query caching with Redis

**High memory usage:**
- Reduce batch sizes in agents
- Use smaller embedding models
- Enable database connection pooling


## 🤝 Contributing

We welcome contributions!

### **Development Setup**

```bash
# Fork and clone
git clone https://github.com/your-username/news-intelligence-platform.git

# Create branch
git checkout -b feature/your-feature

# Make changes and test
pytest

# Commit and push
git commit -m "Add feature"
git push origin feature/your-feature

# Create pull request
```

---