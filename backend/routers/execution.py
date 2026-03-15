import json

from fastapi import APIRouter, HTTPException

from models.schemas import ExecuteRequest, ExecuteResponse
from services.executor import execute_code, execute_submit
from services.problem_loader import get_problem_test_config

router = APIRouter()


@router.post("/run", response_model=ExecuteResponse)
async def run_code(req: ExecuteRequest):
    result = await execute_code(req.code)
    return result


@router.post("/submit", response_model=ExecuteResponse)
async def submit_code(req: ExecuteRequest):
    if not req.problem_slug:
        raise HTTPException(status_code=400, detail="problem_slug is required for submit")

    tc_config = get_problem_test_config(req.problem_slug)
    if not tc_config:
        raise HTTPException(status_code=404, detail="Problem test cases not found")

    result = await execute_submit(
        code=req.code,
        test_cases_json=json.dumps(tc_config["cases"]),
        reference_fn=tc_config.get("reference_fn", "None"),
        entry_function=tc_config.get("entry_function", "solution"),
        tolerance=tc_config.get("tolerance", 1e-5),
    )
    return result
