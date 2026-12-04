from pydantic import BaseModel, Field
from typing import List, Optional


class Job(BaseModel):
    job_id: str
    title: str
    company: str
    description: str

    skills: List[str] = Field(default_factory=list)

    location: str
    experience_years: Optional[int] = 0

    employment_type: str = "Full-time"

    salary_min: Optional[float] = None
    salary_max: Optional[float] = None

    created_at: Optional[str] = None
    updated_at: Optional[str] = None