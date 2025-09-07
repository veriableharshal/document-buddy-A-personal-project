import os
from dotenv import load_dotenv
load_dotenv("utils/secret/.env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
INSTRUCTION_PATH = r".\prompts\instruction_prompt.txt"
