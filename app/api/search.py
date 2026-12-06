
import logging

from fastapi import APIRouter, HTTPException, Request, status

from app.schemas.search import (
    JobSearchRequest,
    JobSearchResponse,
    HealthResponse
)

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post(
    "/search",
    response_model=JobSearchResponse,
    summary="Search for relevant jobs"
)
def search_jobs(
    payload: JobSearchRequest,
    request: Request
):

    search_service = request.app.state.search_service

    try:

        results = search_service.search(
            query=payload.query,
            top_k=payload.top_k,
            candidate_k=payload.candidate_k,
            location=payload.location
        )

        return results

    except ValueError as exc:

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc)
        )

    except Exception:

        logger.exception("Job search failed")

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Job search service is temporarily unavailable"
        )


@router.get(
    "/jobs/{job_id}",
    summary="Get job details"
)
def get_job(
    job_id: str,
    request: Request
):

    search_service = request.app.state.search_service

    job = search_service.jobs_by_id.get(job_id)

    if job is None:

        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found"
        )

    return job


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Check application health"
)
def health_check(request: Request):

    search_service = getattr(
        request.app.state,
        "search_service",
        None
    )

    if search_service is None:

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Search service is not initialized"
        )

    try:

        elasticsearch_healthy = search_service.es_client.ping()

        if not elasticsearch_healthy:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Elasticsearch is unavailable"
            )

        return {
            "status": "healthy",
            "application": "running",
            "elasticsearch": "connected"
        }

    except HTTPException:
        raise

    except Exception:

        logger.exception("Health check failed")

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Health check failed"
        )
