import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

# Load .env from the project root
env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(env_path)

API_KEY = os.getenv("OPEN_ROUTER")

if not API_KEY:
    raise RuntimeError("OPEN_ROUTER not found")

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=API_KEY
)

response = client.chat.completions.create(
    model="openrouter/free",
    messages=[
        {"role": "user", "content": "Explain what an LLM is in simple English."}
    ]
)

print("Model used:", response.model)
print("Response:", response.choices[0].message.content)