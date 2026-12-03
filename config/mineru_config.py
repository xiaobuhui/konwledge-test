import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

@dataclass
class MineruConfig:
    base_url: str
    api_token: str

#后面的,""是默认值，如果环境变量中没有这个配置项，就用默认值,os是固定的
mineru_config = MineruConfig(
    base_url=os.getenv("MINERU_BASE_URL",""),
    api_token=os.getenv("MINERU_API_TOKEN","")
)