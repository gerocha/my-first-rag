from    pydantic_settings import BaseSettings, SettingsConfigDict

class Setting(BaseSettings):
    openai_api_key: str
    embedding_model: str = "text-embedding-3-small"
    qdrant_path: str = "./qdrant_data"
    collection_name: str = "tech_docs"
    model: str = "gpt-5.4-mini"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

setting: Setting = Setting()
