from fastapi import APIRouter, Request, FastAPI, HTTPException

from src.agents.orchestrator.orchestrator_agent import OrchestratorAgent

router = APIRouter()


@router.get("/health", tags=["Health"])
async def health_check(request: Request):
    """Health check endpoint"""
    return {"status": "ok"}

@router.post("/ingest", tags=["News"])
async def ingest_news(request: Request):
    """Ingest news data endpoint"""
    try:
        result = request.state.orchestrator.ingest_news()
        return {"status": "news ingested", "result": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/search", tags=["Articles"])
async def create_article(query: str, request: Request):
    """Create a new article endpoint"""
    try:
        articles = request.state.orchestrator.query_articles(query)
        return {"status": "articles retrieved", "articles": articles}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/analyze", tags=["Analysis"])
async def analyze_data(request: Request):
    """Analyze data endpoint"""
    try:
        analytics = request.state.orchestrator.get_analytics()
        return {"status": "data analyzed", "analytics": analytics}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
