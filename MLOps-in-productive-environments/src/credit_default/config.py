from pathlib import Path
from typing import List

import yaml
from pydantic import BaseModel


class TargetConfig(BaseModel):
    original_name: str
    new_name: str


class FeaturesConfig(BaseModel):
    clean: List[str]
    robust: List[str]


class Config(BaseModel):
    catalog_name: str
    schema_name: str
    target: List[TargetConfig]
    features: FeaturesConfig
    parameters: dict


def load_config(config_path: str) -> Config:
    with open(Path(config_path)) as f:
        raw = yaml.safe_load(f)
    return Config(**raw)
