from agents import Agent, Runner, OpenAIChatCompletionsModel
from openai import AsyncOpenAI
import os
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware




load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

client = AsyncOpenAI(
    api_key = GEMINI_API_KEY,
    base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
)

model = OpenAIChatCompletionsModel(
    model = "gemini-2.0-flash",
    openai_client = client
)


main_agent = Agent(
    name="Python Expert Agent",
    instructions="You are an expert Python programmer. Write clean, efficient, and well-documented code., and explain on user response with details and easy ways, if user request he is beginners and he want to learn python help him to be an expert python programmer.",
    model=model)

# result = Runner.run_sync(
#     main_agent,
#     "Hello,"
#     )

# print(result.final_output)

# from fastapi import FastAPI

# app = FastAPI()

# @app.get("/")
# def read_root():
#     return {"message": "Hello from Tanveer"}


app = FastAPI()


app.add_middleware(
    CORSMiddleware,
    allow_origins = ["*"], # change "*" to your frontend domain in production
    allow_credentials = True,
    allow_methods = ["*"],
    allow_headers = ["*"],
)

@app.get("/")
def read_root():
    return {"message": "Hello from Agent"}

class ChatMessage(BaseModel):
    message: str

@app.post("/chat")
async def main(req: ChatMessage):
    result = await Runner.run(
        main_agent,
        req.message
    )
    return {"response": result.final_output}
