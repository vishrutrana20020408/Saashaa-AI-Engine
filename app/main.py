# ai-engine/app/main.py

import os
import sys

# Ensure the root directory is in sys.path if run as a script directly
if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import ats, github, health, interview, resume, speech
from app.core.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """
    Application lifespan hooks.

    Use this section for:
    - warm-up initialization
    - model/client bootstrapping
    - health logging
    - graceful cleanup later
    """
    print(f"[AI-ENGINE] Starting service: {settings.APP_NAME} ({settings.APP_ENV})")
    print(f"[AI-ENGINE] Debug mode: {settings.DEBUG}")
    print(f"[AI-ENGINE] Allowed origins: {settings.ALLOWED_ORIGINS}")
    yield
    print("[AI-ENGINE] Shutting down service...")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "AI Engine for the Interview System / Resume Management System.\n\n"
        "This service is responsible for ATS scoring, resume analysis, "
        "resume tailoring, interview intelligence, and GitHub analysis."
    ),
    debug=settings.DEBUG,
    lifespan=lifespan,
)


# ---------------------------------------------------------------------
# CORS
# ---------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------
# Global Exception Handlers
# ---------------------------------------------------------------------
@app.exception_handler(ValueError)
async def value_error_handler(_, exc: ValueError) -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={
            "success": False,
            "message": "Invalid request data.",
            "error": str(exc),
        },
    )


@app.exception_handler(Exception)
async def global_exception_handler(_, exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "message": "Internal AI engine error.",
            "error": str(exc),
        },
    )


# ---------------------------------------------------------------------
# Root / Info Endpoints
# ---------------------------------------------------------------------
@app.get("/", tags=["Root"])
async def root() -> dict:
    return {
        "success": True,
        "message": "AI Engine is running.",
        "data": {
            "service": settings.APP_NAME,
            "version": settings.APP_VERSION,
            "environment": settings.APP_ENV,
            "docs": "/docs",
            "redoc": "/redoc",
        },
    }


@app.get("/ping", tags=["Root"])
async def ping() -> dict:
    return {
        "success": True,
        "message": "pong",
        "data": {
            "service": settings.APP_NAME,
            "version": settings.APP_VERSION,
        },
    }


# ---------------------------------------------------------------------
# API Routers
# ---------------------------------------------------------------------
app.include_router(health.router, prefix="/api/health", tags=["Health"])
app.include_router(ats.router, prefix="/api/ats", tags=["ATS"])
app.include_router(resume.router, prefix="/api/resume", tags=["Resume"])
app.include_router(interview.router, prefix="/api/interview", tags=["Interview"])
app.include_router(github.router, prefix="/api/github", tags=["GitHub"])
app.include_router(speech.router, prefix="/api/speech", tags=["Speech"])


# ---------------------------------------------------------------------
# Local Run Helper
# ---------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.RELOAD,
    )