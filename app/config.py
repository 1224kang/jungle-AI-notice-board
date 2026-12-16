from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# .env 읽기
class Settings(BaseSettings):
    database_url: str
    gemini_api_key: SecretStr
    rag_query_rewrite: bool = True

    model_config = SettingsConfigDict(env_file=".env")

settings=Settings()
