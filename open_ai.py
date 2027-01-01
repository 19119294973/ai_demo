from openai import OpenAI
from config import DASHSCOPE_API_KEY

client = OpenAI(
    api_key=DASHSCOPE_API_KEY,
    base_url="https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1",
)