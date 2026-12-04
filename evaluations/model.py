import os

from deepeval.models import GeminiModel
from dotenv import load_dotenv

load_dotenv()

eval_model = GeminiModel(
    model="gemini-3.5-flash-lite",
    api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
)