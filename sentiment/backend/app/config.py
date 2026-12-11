from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    app_env: str = "development"
    database_path: Path = Path("artifacts/analyses.sqlite3")
    model_dir: Path = Path("artifacts")
    max_batch_size: int = 500
    frontend_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    twscrape_cookies_file: Path = Field(
        default=Path("artifacts/x-cookies.json"),
        validation_alias=AliasChoices("TWSCRAPE_COOKIES_FILE", "TWIFORK_COOKIES_FILE"),
    )
    twscrape_db_path: Path = Path("artifacts/twscrape.db")
    twscrape_search_product: str = Field(
        default="Latest",
        validation_alias=AliasChoices("TWSCRAPE_SEARCH_PRODUCT", "TWIFORK_SEARCH_PRODUCT"),
    )
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @property
    def origins(self) -> list[str]:
        return [origin.strip() for origin in self.frontend_origins.split(",") if origin.strip()]

settings = Settings()
