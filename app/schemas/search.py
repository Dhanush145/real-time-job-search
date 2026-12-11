
from pydantic import BaseModel, Field, field_validator, model_validator


class JobSearchRequest(BaseModel):

    query: str = Field(
        ...,
        min_length=2,
        max_length=500,
        description="Natural language job search query"
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20
    )

    candidate_k: int = Field(
        default=8,
        ge=1,
        le=100
    )

    location: str | None = Field(
        default=None,
        max_length=100
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, value):
        value = value.strip()

        if not value:
            raise ValueError("Query cannot be empty")

        return value

    @field_validator("location")
    @classmethod
    def normalize_location(cls, value):
        if value is not None:
            value = value.strip()

            if not value:
                return None

        return value

    @model_validator(mode="after")
    def validate_candidate_limit(self):

        if self.top_k > self.candidate_k:
            raise ValueError(
                "top_k cannot be greater than candidate_k"
            )

        return self


class JobSearchResult(BaseModel):

    rank: int

    job_id: str

    title: str

    company: str

    location: str

    skills: list[str]

    experience_years: int | None = None

    employment_type: str

    rrf_score: float

    rerank_score: float

    retrieved_by: list[str]

    source_scores: dict[int, float | None]


class JobSearchResponse(BaseModel):

    query: str

    total_results: int

    retrieval: list[str]

    ranking: str

    results: list[JobSearchResult]


class HealthResponse(BaseModel):

    status: str

    application: str

    elasticsearch: str
