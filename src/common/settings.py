from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    app_name: str = "Insurance Claims Investigator"
    environment: str = "development"
    project_root: Path = Path(__file__).resolve().parents[2]
    data_dir: Path = Field(default=Path("datasets"))
    model_dir: Path = Field(default=Path("models"))
    output_dir: Path = Field(default=Path("outputs"))
    log_dir: Path = Field(default=Path("logs"))

    qdrant_url: str = "http://localhost:6333"
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "change-me"

    torch_device: str = "cpu"
    yolo_model: str = "yolov8n.pt"
    vlm_model: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    llm_model: str = "Qwen/Qwen2.5-7B-Instruct"
    embedding_model: str = "BAAI/bge-m3"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"


@lru_cache
def get_settings() -> Settings:
    return Settings()
