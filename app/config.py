from pydantic_settings import BaseSettings, SettingsConfigDict

# .env 읽기
class Settings(BaseSettings):
    database_url: str

    model_config = SettingsConfigDict(env_file=".env")

settings=Settings()
