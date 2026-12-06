
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    APP_NAME: str = "Real-Time Semantic Job Search Engine"
    APP_VERSION: str = "1.0.0"

    API_PREFIX: str = "/api/v1"

    DEFAULT_TOP_K: int = 5
    DEFAULT_CANDIDATE_K: int = 8

    MAX_TOP_K: int = 20
    MAX_CANDIDATE_K: int = 100

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore"
    )


settings = Settings()
