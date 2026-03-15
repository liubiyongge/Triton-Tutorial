from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routers import tutorials, problems, execution

app = FastAPI(title="Triton Tutorial API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(tutorials.router, prefix="/api/tutorials", tags=["tutorials"])
app.include_router(problems.router, prefix="/api/problems", tags=["problems"])
app.include_router(execution.router, prefix="/api/execute", tags=["execution"])


@app.get("/api/health")
async def health():
    return {"status": "ok"}
