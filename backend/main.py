from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routers import tutorials, problems, execution, quizzes, user_activity
from services.database import init_db, close_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield
    close_db()


app = FastAPI(title="Triton Tutorial API", version="0.1.0", lifespan=lifespan)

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
app.include_router(quizzes.router, prefix="/api/quizzes", tags=["quizzes"])
app.include_router(user_activity.router, prefix="/api/user", tags=["user"])


@app.get("/api/health")
async def health():
    return {"status": "ok"}
