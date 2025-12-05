import datetime
from contextlib import asynccontextmanager
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from starlette import status
from starlette.responses import JSONResponse

from src.agents.orchestrator.orchestrator_agent import OrchestratorAgent
from src.config import config
from src.server.router import router
from src.storage.chromadb_manager import ChromaDBManager
from src.storage.postgres_manager import PostgreSQLManager


@asynccontextmanager
async def lifespan(app: FastAPI):

    global postgres_manager
    try:
        postgres_manager = PostgreSQLManager()
        chroma_manager = ChromaDBManager()
        orchestrator = OrchestratorAgent()
        yield {
            'postgres_manager': postgres_manager,
            'chroma_manager': chroma_manager,
            'orchestrator': orchestrator
        }
    except Exception as e:
        raise
    finally:
        postgres_manager.close()



app = FastAPI(
    title=config.APP_NAME,
    description=config.DESCRIPTION,
    version=config.VERSION,
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router)

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Handle HTTP exceptions"""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "success": False,
            "error": exc.detail,
            "error_code": f"HTTP_{exc.status_code}",
            "timestamp": datetime.datetime.now(datetime.UTC).isoformat()
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle general exceptions"""
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "success": False,
            "error": "Internal server error",
            "error_code": "INTERNAL_ERROR",
            "timestamp": datetime.datetime.now(datetime.UTC).isoformat()
        }
    )

if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8200,
        log_level="info"
    )
