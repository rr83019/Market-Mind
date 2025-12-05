# Architecture Documentation

## News Intelligence Platform - System Design & Technical Decisions

**Version**: 1.0.0  
**Last Updated**: December 2024

---

## 1. System Overview

### 1.1 Purpose

The News Intelligence Platform is a **multi-agentic system** designed to:
- Automatically ingest financial news from multiple sources
- Extract structured entities with high precision
- Analyze stock market impact with confidence scoring
- Enable intelligent, context-aware search using LLM
- Provide real-time analytics and insights

### 1.2 High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        API Layer (FastAPI)                      │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐         │
│  │ REST Routes  │  │  WebSocket   │  │ Auth/Security│         │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘         │
└─────────┼──────────────────┼──────────────────┼────────────────┘
          │                  │                  │
          └──────────────────┼──────────────────┘
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                   Orchestration Layer (LangGraph)               │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │              Central Orchestrator Agent                   │  │
│  │  - Task Planning & Decomposition                          │  │
│  │  - Dependency Management                                  │  │
│  │  - Error Recovery & Retry                                 │  │
│  │  - Progress Tracking                                      │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
          │
          └────────────────┬─────────────────────┐
                           ▼                     ▼
┌─────────────────────────────────────┐  ┌─────────────────────────┐
│        Processing Agents            │  │    Intelligence Agents  │
│  ┌──────────────────────────────┐  │  │  ┌───────────────────┐ │
│  │  Ingestion Agent             │  │  │  │  LLM Query Agent  │ │
│  │  - RSS parsing               │  │  │  │  - Intent analysis│ │
│  │  - Content extraction        │  │  │  │  - Context expand │ │
│  │  - Normalization             │  │  │  │  - Query optimize │ │
│  └──────────────────────────────┘  │  │  └───────────────────┘ │
│  ┌──────────────────────────────┐  │  │  ┌───────────────────┐ │
│  │  Deduplication Agent         │  │  │  │  Entity Agent     │ │
│  │  - Semantic similarity       │  │  │  │  - Multi-model NER│ │
│  │  - Clustering (Union-Find)   │  │  │  │  - Impact scoring │ │
│  │  - Article consolidation     │  │  │  │  - Sentiment      │ │
│  └──────────────────────────────┘  │  │  └───────────────────┘ │
└─────────────────────────────────────┘  └─────────────────────────┘
          │                                         │
          └─────────────────┬───────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Storage & Retrieval Layer                    │
│  ┌──────────────────────┐  ┌──────────────────────────────┐   │
│  │   PostgreSQL         │  │        ChromaDB              │   │
│  │  - Structured data   │  │  - Vector embeddings         │   │
│  │  - Full-text search  │  │  - Semantic search           │   │
│  │  - Relational data   │  │  - HNSW index               │   │
│  └──────────────────────┘  └──────────────────────────────┘   │
│  ┌──────────────────────┐                                      │
│  │       Redis          │                                      │
│  │  - Caching           │                                      │
│  │  - Session storage   │                                      │
│  └──────────────────────┘                                      │
└─────────────────────────────────────────────────────────────────┘
```

### 1.3 Technology Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **API** | FastAPI 0.104+ | RESTful API with async support |
| **Orchestration** | LangGraph 0.0.11 | State machine workflow management |
| **LLM** | Claude (Anthropic) | Natural language understanding |
| **NLP** | spaCy, Transformers | Entity extraction, embeddings |
| **Structured DB** | PostgreSQL 15 | Relational data storage |
| **Vector DB** | ChromaDB 0.4.18 | Semantic search |
| **Deployment** | Docker, K8s | Containerization & orchestration |

---

## 2. Architecture Principles

### 2.1 Design Principles

#### **1. Agent Autonomy**
Each agent is **self-contained** with:
- Clear input/output contracts
- Independent state management
- Error handling and recovery
- Performance metrics

#### **2. Separation of Concerns**
```
┌─────────────────┐
│  API Layer      │ → HTTP interface
├─────────────────┤
│  Orchestration  │ → Workflow coordination
├─────────────────┤
│  Agent Layer    │ → Business logic
├─────────────────┤
│  Storage Layer  │ → Data persistence
└─────────────────┘
```

#### **3. Fail-Safe Design**
- **Graceful Degradation**: System continues with reduced functionality
- **Circuit Breakers**: Prevent cascade failures
- **Retry Logic**: Exponential backoff for transient errors
- **Fallback Mechanisms**: Rule-based alternatives when LLM unavailable



---

## 3. Multi-Agent Architecture

### 3.1 Agent Design Pattern

Each agent follows the **LangGraph State Machine Pattern**:

```python
@dataclass
class AgentState:
    """Agent-specific state"""
    input_data: Any
    processing_state: Dict[str, Any]
    output_data: Any
    status: str
    error: Optional[str]

def create_agent_graph():
    workflow = StateGraph(AgentState)
    
    # Nodes: Independent processing units
    workflow.add_node("validate_input", validate)
    workflow.add_node("process", process)
    workflow.add_node("store_output", store)
    
    # Edges: State transitions
    workflow.add_edge("validate_input", "process")
    workflow.add_edge("process", "store_output")
    
    return workflow.compile()
```

**Benefits:**
- **Clear state transitions**: Easy to understand and debug
- **Checkpointing**: Resume from failure points
- **Testing**: Each node tested independently
- **Monitoring**: Track state at each step


### 3.3 Detailed Agent Specifications

#### **3.3.1 Ingestion Agent**

**Responsibility**: Fetch and normalize news articles


**Key Algorithms:**
- **RSS Parsing**: feedparser with error recovery
- **Content Extraction**: BeautifulSoup with smart text detection
- **Normalization**: ISO 8601 dates, UTF-8 encoding

**Error Handling:**
- Malformed RSS: Skip entry, continue
- Network timeout: Retry with exponential backoff (2^n seconds)
- Parse errors: Log and mark as failed

#### **3.3.2 Deduplication Agent**

**Responsibility**: Identify semantic duplicates

**Algorithm: Reciprocal Rank Fusion + Union-Find**

```python
# 1. Generate embeddings
embeddings = model.encode(articles)

# 2. Compute similarity matrix
similarity = cosine_similarity(embeddings)

# 3. Union-Find clustering
def find(x):
    if parent[x] != x:
        parent[x] = find(parent[x])
    return parent[x]

def union(x, y):
    root_x, root_y = find(x), find(y)
    if root_x != root_y:
        parent[root_x] = root_y

# 4. Cluster articles with similarity > threshold
for i, j in similar_pairs:
    if similarity[i][j] > THRESHOLD:
        union(i, j)
```

**Similarity Scoring:**
- Title similarity: 40% weight
- Content similarity: 50% weight
- Temporal proximity: 10% weight

**Thresholds:**
- Exact duplicates: 0.95+
- Semantic duplicates: 0.75 - 0.95
- Different stories: < 0.75

#### **3.3.3 Entity Extraction Agent**

**Responsibility**: Extract entities with ≥90% precision

**Multi-Model Approach:**

```
Input Text
    │
    ├─ spaCy NER ──────────┐
    ├─ Transformer NER ────┤
    ├─ Pattern Matching ───┼─→ Entity Merger → Output
    └─ Knowledge Base ─────┘    (Confidence weighted)
```

**Confidence Calculation:**
```python
def calculate_confidence(entity):
    base_score = model_confidence  # From model
    
    # Boost for multiple model agreement
    if agreed_by_multiple_models:
        base_score *= 1.2
    
    # Boost for knowledge base match
    if in_knowledge_base:
        base_score = 1.0
    
    # Penalize low-frequency entities
    if frequency < threshold:
        base_score *= 0.8
    
    return min(base_score, 1.0)
```

**Stock Impact Scoring:**

| Impact Type | Confidence | Logic |
|------------|-----------|-------|
| Direct mention | 1.0 | Company name in text |
| Sector-wide | 0.7-0.8 | Sector mentioned + company in sector |
| Regulatory | 0.7-0.85 | Regulator + affected sector |
| Thematic | 0.5-0.7 | Semantic similarity to theme |

#### **3.3.4 Storage Agent**

**Responsibility**: Dual database management

**Architecture:**

```
                 ┌─────────────────┐
                 │  Storage Agent  │
                 └────────┬────────┘
                          │
        ┌─────────────────┴─────────────────┐
        ▼                                   ▼
┌─────────────────┐              ┌──────────────────┐
│   PostgreSQL    │              │    ChromaDB      │
│                 │              │                  │
│ • Articles      │              │ • Title vectors  │
│ • Entities      │              │ • Content vectors│
│ • Stocks        │◄─────────────┤ • Metadata       │
│ • Relations     │  Sync IDs    │ • HNSW index    │
└─────────────────┘              └──────────────────┘
```

**Synchronization Strategy:**
1. Write to PostgreSQL (source of truth)
2. Generate embedding
3. Write to ChromaDB with same ID
4. Transaction: Rollback both on failure

**Query Strategy:**
```python
def hybrid_query(query_text):
    # 1. Keyword search (PostgreSQL)
    keyword_results = pg.full_text_search(query_text)
    
    # 2. Semantic search (ChromaDB)
    semantic_results = chroma.similarity_search(query_text)
    
    # 3. Merge with RRF
    merged = reciprocal_rank_fusion(
        keyword_results, 
        semantic_results
    )
    
    return merged
```

#### **3.3.5 LLM Query Agent**

**Responsibility**: Context-aware intelligent search

**Three-Stage Process:**

**Stage 1: Intent Analysis**
```python
def analyze_intent(query):
    prompt = f"""Analyze this query: "{query}"
    
    Extract:
    1. Intent type (company, sector, regulator, theme)
    2. Entities mentioned
    3. Temporal context
    4. Search strategy
    
    Return JSON format."""
    
    return llm.invoke(prompt)
```

**Stage 2: Context Expansion**
```python
def expand_context(intent):
    # Company query → Add sector + related companies
    if intent.type == "company":
        companies = [intent.company]
        sector = knowledge_graph.get_sector(intent.company)
        companies.extend(get_sector_companies(sector))
        return companies, [sector]
    
    # Sector query → Add all companies in sector
    elif intent.type == "sector":
        return get_sector_companies(intent.sector), [intent.sector]
```

**Stage 3: Query Generation**
```python
def generate_queries(expanded_context):
    queries = []
    
    # Direct queries (weight: 1.0)
    for company in expanded_context.companies:
        queries.append({
            'type': 'keyword',
            'text': company,
            'weight': 1.0
        })
    
    # Sector queries (weight: 0.75)
    for sector in expanded_context.sectors:
        queries.append({
            'type': 'semantic',
            'text': f"{sector} sector news",
            'weight': 0.75
        })
    
    return queries
```

#### **3.3.6 Orchestrator Agent**

**Responsibility**: Workflow coordination

**Task Planning Algorithm:**

```python
def plan_workflow(user_request):
    # 1. Decompose request into tasks
    tasks = llm_decompose(user_request)
    
    # 2. Build dependency graph
    graph = build_dependency_graph(tasks)
    
    # 3. Topological sort for execution order
    execution_order = topological_sort(graph)
    
    # 4. Assign to agents
    workflow = []
    for task in execution_order:
        agent = select_agent(task.type)
        workflow.append(WorkflowTask(
            agent=agent,
            task=task,
            dependencies=graph[task]
        ))
    
    return workflow
```

**Execution Engine:**

```python
async def execute_workflow(workflow):
    completed = set()
    
    while workflow.has_pending_tasks():
        # Get tasks with satisfied dependencies
        ready_tasks = workflow.get_ready_tasks(completed)
        
        # Execute in parallel
        results = await asyncio.gather(*[
            execute_task(task) for task in ready_tasks
        ])
        
        # Update completed set
        for task, result in zip(ready_tasks, results):
            if result.success:
                completed.add(task.id)
            else:
                handle_failure(task, result)
```

---

## 4. Data Flow & Processing Pipeline

### 4.1 End-to-End Data Flow

```
┌──────────────┐
│  RSS Feeds   │
└──────┬───────┘
       │ (1) HTTP GET
       ▼
┌─────────────────────────────────────────┐
│         Ingestion Agent                 │
│  • Parse RSS XML                        │
│  • Extract articles                     │
│  • Normalize metadata                   │
└──────┬──────────────────────────────────┘
       │ Articles (JSON)
       ▼
┌─────────────────────────────────────────┐
│      Deduplication Agent                │
│  • Generate embeddings                  │
│  • Calculate similarities               │
│  • Cluster duplicates                   │
│  • Consolidate articles                 │
└──────┬──────────────────────────────────┘
       │ Unique Articles
       ▼
┌─────────────────────────────────────────┐
│      Entity Extraction Agent            │
│  • Multi-model NER                      │
│  • Entity disambiguation                │
│  • Stock impact analysis                │
│  • Sentiment analysis                   │
└──────┬──────────────────────────────────┘
       │ Articles + Entities + Impacts
       ▼
┌─────────────────────────────────────────┐
│         Storage Agent                   │
│  PostgreSQL:                            │
│   • INSERT articles                     │
│   • INSERT entities                     │
│   • INSERT stock_impacts                │
│  ChromaDB:                              │
│   • Generate embeddings                 │
│   • Store in vector index               │
└──────┬──────────────────────────────────┘
       │ Stored & Indexed
       ▼
┌─────────────────────────────────────────┐
│         Query Agent                     │
│  • Parse user query                     │
│  • Expand context (LLM)                 │
│  • Execute hybrid search                │
│  • Rank & return results                │
└──────┬──────────────────────────────────┘
       │ Search Results
       ▼
┌──────────────┐
│   User/API   │
└──────────────┘
```

### 4.2 Data Models

#### **Article Model**
```sql
CREATE TABLE articles (
    article_id VARCHAR(255) PRIMARY KEY,
    title TEXT NOT NULL,
    content TEXT,
    url TEXT UNIQUE,
    source_name VARCHAR(255),
    published_date TIMESTAMP,
    
    -- Metadata
    word_count INTEGER,
    reading_time_minutes INTEGER,
    is_duplicate BOOLEAN DEFAULT FALSE,
    duplicate_cluster_id VARCHAR(255),
    
    -- Full-text search
    search_vector tsvector,
    
    -- Timestamps
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

#### **Entity Model**
```sql
CREATE TABLE entities (
    entity_id SERIAL PRIMARY KEY,
    article_id VARCHAR(255) REFERENCES articles(article_id),
    entity_text TEXT NOT NULL,
    entity_type VARCHAR(50),  -- company, sector, person, etc.
    confidence FLOAT,
    start_pos INTEGER,
    end_pos INTEGER,
    normalized_name VARCHAR(255)
);
```

#### **Stock Impact Model**
```sql
CREATE TABLE stock_impacts (
    impact_id SERIAL PRIMARY KEY,
    article_id VARCHAR(255) REFERENCES articles(article_id),
    stock_symbol VARCHAR(20),
    company_name VARCHAR(255),
    confidence FLOAT,
    impact_type VARCHAR(50),  -- direct, sector, regulatory
    sentiment VARCHAR(20),    -- positive, negative, neutral
    reasoning TEXT
);
```

---

## 5. Storage Architecture

### 5.1 Dual Storage Strategy

**Why Two Databases?**

| Feature | PostgreSQL | ChromaDB |
|---------|-----------|----------|
| **Data Type** | Structured, relational | Unstructured vectors |
| **Query Type** | Exact match, aggregations | Semantic similarity |
| **Indexing** | B-tree, GIN, GiST | HNSW (Hierarchical NSW) |
| **ACID** | Full ACID compliance | Eventually consistent |
| **Use Case** | Metadata, relations | Semantic search |

**Complementary Strengths:**
- PostgreSQL: "Find articles from Economic Times published last week"
- ChromaDB: "Find articles similar to this one"
- Combined: "Find similar articles from Economic Times last week"

### 5.2 PostgreSQL Schema Design

**Indexing Strategy:**

```sql
-- B-tree indexes for exact lookups
CREATE INDEX idx_articles_published_date 
ON articles(published_date DESC);

CREATE INDEX idx_articles_source 
ON articles(source_name);

-- GIN indexes for full-text search
CREATE INDEX idx_articles_search_vector 
ON articles USING GIN(search_vector);

-- GIN indexes for array columns
CREATE INDEX idx_articles_categories 
ON articles USING GIN(categories);

-- Trigram index for fuzzy search
CREATE INDEX idx_articles_title_trgm 
ON articles USING GIN(title gin_trgm_ops);

-- Composite indexes for common queries
CREATE INDEX idx_articles_source_date 
ON articles(source_name, published_date DESC);
```

**Query Optimization:**

```sql
-- Automatic search vector maintenance
CREATE TRIGGER articles_search_vector_update
BEFORE INSERT OR UPDATE ON articles
FOR EACH ROW EXECUTE FUNCTION update_search_vector();

CREATE FUNCTION update_search_vector()
RETURNS TRIGGER AS $$
BEGIN
    NEW.search_vector := 
        setweight(to_tsvector('english', COALESCE(NEW.title, '')), 'A') ||
        setweight(to_tsvector('english', COALESCE(NEW.description, '')), 'B') ||
        setweight(to_tsvector('english', COALESCE(NEW.content, '')), 'C');
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
```

### 5.3 ChromaDB Configuration

**Collection Setup:**

```python
collection = client.create_collection(
    name="news_articles",
    metadata={
        "hnsw:space": "cosine",  # Cosine similarity
        "hnsw:construction_ef": 200,  # Build quality
        "hnsw:M": 16  # Connectivity
    }
)
```

**Embedding Strategy:**

```python
# Use sentence-transformers for embeddings
model = SentenceTransformer('all-MiniLM-L6-v2')

# Embed title + description + snippet
def create_searchable_text(article):
    return f"{article.title} {article.description} {article.content[:500]}"

embedding = model.encode(create_searchable_text(article))
```
---

## 6. LLM Integration

### 6.1 LLM Provider: Anthropic Claude

**Model Selection:**
- **Primary**: `claude-sonnet-4` (balanced performance/cost)
- **Fallback**: `claude-haiku-4` (faster, lower cost)

### 6.2 LLM Usage Patterns

#### **Pattern 1: Query Understanding**

```python
def analyze_query_with_llm(query):
    prompt = f"""Analyze this financial news query:
    
    Query: "{query}"
    
    Extract and return ONLY JSON:
    {{
      "intent_type": "company_specific|sector_wide|regulatory|thematic",
      "companies": ["company1", "company2"],
      "sectors": ["sector1"],
      "regulators": ["regulator1"],
      "themes": ["theme1"],
      "reasoning": "explanation"
    }}"""
    
    response = client.messages.create(
        model="claude-sonnet-4",
        max_tokens=2000,
        temperature=0,  # Deterministic
        messages=[{"role": "user", "content": prompt}]
    )
    
    return json.loads(response.content[0].text)
```

#### **Pattern 2: Context Expansion**

```python
def expand_context_with_llm(query_intent):
    prompt = f"""Given this query intent, suggest context expansion:
    
    Intent: {query_intent}
    
    Provide expansion strategy in JSON:
    {{
      "expanded_companies": ["additional companies to include"],
      "expanded_sectors": ["related sectors"],
      "search_strategy": "explanation of retrieval approach",
      "structured_queries": [
        {{"type": "keyword", "text": "...", "weight": 1.0}}
      ]
    }}"""
    
    # ... LLM call
```

### 6.3 LLM Cost Optimization

**Strategies:**

1. **Caching**: Cache LLM responses for common queries
```python
@lru_cache(maxsize=1000)
def cached_llm_analysis(query):
    return analyze_query_with_llm(query)
```

2. **Batching**: Process multiple queries in one call
```python
def batch_analyze(queries):
    combined_prompt = "\n".join([
        f"{i}. {q}" for i, q in enumerate(queries)
    ])
    # Single LLM call for all queries
```

3. **Token Management**: Truncate long content
```python
def truncate_for_llm(text, max_tokens=4000):
    encoding = tiktoken.get_encoding("cl100k_base")
    tokens = encoding.encode(text)
    return encoding.decode(tokens[:max_tokens])
```

4. **Fallback Logic**: Use rules when LLM unavailable
```python
def analyze_query(query):
    try:
        return analyze_with_llm(query)
    except Exception:
        return analyze_with_rules(query)  # Fallback
```
