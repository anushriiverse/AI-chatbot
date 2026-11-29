import os
from dotenv import load_dotenv
from google import genai
from google.genai import errors
import time
from pathlib import Path

print("Starting test...")

# Locate the .env file in the project root
env_path = Path(__file__).resolve().parent.parent / ".env"

load_dotenv(dotenv_path=env_path, override=True)

API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

print("Environment file found:", env_path.exists())
print("API key loaded:", bool(API_KEY))
print("API key length:", len(API_KEY))
print("Key has surrounding whitespace:", API_KEY != API_KEY.strip())
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

print("API key loaded:", bool(API_KEY))
print("Model:", MODEL)

client = genai.Client(api_key=API_KEY)

print("Sending request to Gemini...")

for attempt in range(3):
    try:
        response = client.models.generate_content(
            model=MODEL,
            contents="Explain machine learning in one sentence."
        )

        print(response.text)
        break

    except errors.ServerError as e:
        print(f"Attempt {attempt + 1} failed: {e}")

        if attempt == 2:
            print("Gemini is still unavailable. Try again later.")
        else:
            time.sleep(3)