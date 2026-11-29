import os
import logging
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from google import genai
from pathlib import Path
from google.genai import errors

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

logger.info("Starting test...")

# Locate the .env file in the project root
env_path = Path(__file__).resolve().parent.parent / ".env"

load_dotenv(dotenv_path=env_path, override=True)

API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

print("Environment file found:", env_path.exists())
print("API key loaded:", bool(API_KEY))
print("API key length:", len(API_KEY))
print("Key has surrounding whitespace:", API_KEY != API_KEY.strip())
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY is not set in the .env")

client = genai.Client(api_key=API_KEY)

app = FastAPI(title="AI Chatbot API")

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10000, description="The message to send to the AI model.")

class ChatResponse(BaseModel):
    response: str 

@app.get("/")
def home():
    return {"message": "AI chatbot is running"}

print("sending message to gemini...")
@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):

    message = request.message.strip()

    if not message:
        raise HTTPException(status_code=422, detail="Message cannot be empty")
    try:
        response = await client.aio.models.generate_content(
            model=MODEL,
            contents=message
        )
        if not response.text:
            raise HTTPException(status_code=502, detail="No response from the AI model")
        return ChatResponse(response=response.text)
    
    except errors.APIError as e:
        logger.exception("Gemini API request failed")
        raise HTTPException(status_code=502, detail=f"Gemini API request failed: {e}")

    except HTTPException as e:
        raise

    except Exception as e:
        logger.exception("Unexpected error occurred")
        raise HTTPException(status_code=500, detail=f"Unexpected error occurred: {e}")
