from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_env: str = "development"
    database_path: Path = Path("artifacts/analyses.sqlite3")
    model_dir: Path = Path("artifacts")
    max_batch_size: int = 500
    frontend_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    twifork_cookies_file: Path = Path("artifacts/twifork-cookies.json")
    twifork_search_product: str = "Latest"
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @property
    def origins(self) -> list[str]:
        return [origin.strip() for origin in self.frontend_origins.split(",") if origin.strip()]


settings = Settings()
