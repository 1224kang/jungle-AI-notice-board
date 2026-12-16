from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.db import Base, engine
from app.models import models
from app.routers import agent, comments, posts, rag

Base.metadata.create_all(bind=engine)  # Alembic으로 추후 변경

app = FastAPI()
app.include_router(posts.posts)
app.include_router(comments.comments)
app.include_router(rag.rag)
app.include_router(agent.agent)

static_directory = Path(__file__).with_name("static")
app.mount("/static", StaticFiles(directory=static_directory), name="static")


@app.get("/", include_in_schema=False)
def read_board():
    return FileResponse(static_directory / "index.html")


@app.get("/assistant", include_in_schema=False)
def read_assistant():
    return FileResponse(static_directory / "assistant.html")


@app.get("/agent", include_in_schema=False)
def read_agent():
    return FileResponse(static_directory / "agent.html")
