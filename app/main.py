import asyncio
import os
import logging
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from google import genai
from pathlib import Path
from google.genai import errors
from openai import OpenAI , AsyncOpenAI

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

logger.info("Starting test...")

# Locate the .env file in the project root
env_path = Path(__file__).resolve().parent.parent / ".env"

load_dotenv(dotenv_path=env_path, override=True)

API_KEY = os.getenv("OPEN_ROUTER", "").strip()

print("Environment file found:", env_path.exists())
print("API key loaded:", bool(API_KEY))
print("API key length:", len(API_KEY))
print("Key has surrounding whitespace:", API_KEY != API_KEY.strip())
MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/free")

if not API_KEY:
    raise RuntimeError("OPEN ROUTER KEY is not set in the .env")

client = AsyncOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPEN_ROUTER")
)

app = FastAPI(title="AI Chatbot API")

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10000, description="The message to send to the AI model.")

class ChatResponse(BaseModel):
    response: str 

@app.get("/")
def home():
    return {"message": "AI chatbot is running"}

print("sending message to openrouter...")

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):

    message = request.message.strip()

    if not message:
        raise HTTPException(status_code=422, detail="Message cannot be empty")

    for attempt in range(3):
        try:
            response = await client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": message}],
                max_tokens=200
            )
            response_text = response.choices[0].message.content if response.choices else None
            if not response_text:
                raise HTTPException(status_code=502, detail="No response from the AI model")
            return ChatResponse(response=response_text)

        except errors.ServerError:
            logger.warning(
                f"model unavailable. Attempt {attempt + 1}/3"
            )

            if attempt == 2:
                raise HTTPException(
                    status_code=503,
                    detail="model is temporarily unavailable. Try again later."
                )

            await asyncio.sleep(2 ** attempt)
        
        except errors.APIError as e:
            logger.exception("model API request failed")
            raise HTTPException(status_code=502, detail=f"model API request failed: {e}")

        except HTTPException as e:
            raise

        except Exception as e:
            logger.exception("Unexpected error occurred")
            raise HTTPException(status_code=500, detail=f"Unexpected error occurred: {e}")
