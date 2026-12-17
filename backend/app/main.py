from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routes import router

app = FastAPI(title="Cross-Domain Vibe Translator", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router, prefix="/api/v1")

@app.get("/")
def root():
    return {"name": "Cross-Domain Vibe Translator", "status": "running"}

@app.get("/api/v1/health")
def health():
    return {"status": "ok"}
