
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.search import router
from app.core.config import settings
from app.services.hybrid_search import HybridSearchService
from app.api.jobs import router as jobs_router


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Starting Job Search API...")

    search_service = None

    try:

        # Initialize all search components once
        search_service = HybridSearchService()

        app.state.search_service = search_service
        
        from app.indexing.incremental_indexer import IncrementalIndexingService

        indexing_service = IncrementalIndexingService(
                search_service
            )

        app.state.indexing_service = indexing_service

        logger.info("Search service initialized successfully")

        yield

    finally:

        if search_service is not None:

            search_service.close()

            logger.info("Search service resources closed")

        logger.info("Shutting down Job Search API")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "Hybrid job search using FAISS, Elasticsearch BM25, "
        "Reciprocal Rank Fusion and Cross-Encoder reranking."
    ),
    lifespan=lifespan
)


app.include_router(
    router,
    prefix=settings.API_PREFIX,
    tags=["Job Search"]
)

app.include_router(
    jobs_router,
    prefix=settings.API_PREFIX,
    tags=["Job Management"]
)

@app.get("/")
def root():

    return {
        "message": "Welcome to Real-Time Semantic Job Search Engine",
        "version": settings.APP_VERSION,
        "docs": "/docs"
    }
