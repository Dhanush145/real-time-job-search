
import logging

from fastapi import APIRouter, HTTPException, Request, status

from app.models.job import Job

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post(
    "/jobs",
    status_code=status.HTTP_201_CREATED
)
def create_job(
    payload: Job,
    request: Request
):

    service = request.app.state.indexing_service

    try:

        return service.add_job(
            payload.model_dump(mode="json")
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=409,
            detail=str(exc)
        )

    except Exception:

        logger.exception("Failed to create job")

        raise HTTPException(
            status_code=500,
            detail="Failed to create job"
        )


@router.put("/jobs/{job_id}")
def update_job(
    job_id: str,
    payload: Job,
    request: Request
):

    service = request.app.state.indexing_service

    try:

        return service.update_job(
            job_id,
            payload.model_dump(mode="json")
        )

    except KeyError:

        raise HTTPException(
            status_code=404,
            detail="Job not found"
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

    except Exception:

        logger.exception("Failed to update job")

        raise HTTPException(
            status_code=500,
            detail="Failed to update job"
        )


@router.delete("/jobs/{job_id}")
def delete_job(
    job_id: str,
    request: Request
):

    service = request.app.state.indexing_service

    try:

        return service.delete_job(job_id)

    except KeyError:

        raise HTTPException(
            status_code=404,
            detail="Job not found"
        )

    except Exception:

        logger.exception("Failed to delete job")

        raise HTTPException(
            status_code=500,
            detail="Failed to delete job"
        )
