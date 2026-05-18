"""
ui/app.py
FastAPI-based frontend server that serves a dynamic HTML/JS UI.
It replaces the old Streamlit UI.

Run:
    uvicorn ui.app:app --host 0.0.0.0 --port 8501
"""

import os
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

# Configuration
API_BASE = os.getenv("API_BASE", "http://127.0.0.1:8080")
BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="Product Search UI")

# Mount static files (CSS, JS, images)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

# Jinja2 Templates
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

@app.get("/", response_class=HTMLResponse)
async def serve_ui(request: Request):
    """
    Serves the main search interface.
    Passes the API_BASE to the template so the frontend JS knows where to send queries.
    """
    return templates.TemplateResponse(
        request=request, 
        name="index.html", 
        context={"API_BASE": API_BASE}
    )
