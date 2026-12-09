from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: SecretStr = SecretStr("")
    openai_model: str = "gpt-6-luna"
    openai_timeout_seconds: float = Field(default=45, gt=0, le=120)
    ai_max_concurrent_calls: int = Field(default=3, ge=1, le=20)
    ai_max_output_tokens: int = Field(default=6000, ge=256, le=16000)
    discovery_timeout_seconds: float = Field(default=20, gt=0, le=60)
    discovery_max_concurrent_pages: int = Field(default=2, ge=1, le=10)
    # Keep False unless you deliberately test a chatbot on localhost or a private network.
    discovery_allow_private_hosts: bool = False

