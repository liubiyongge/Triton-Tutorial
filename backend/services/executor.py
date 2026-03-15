"""Sandboxed code execution engine using subprocess.

Triton's @triton.jit requires source in physical .py files, so we write
user code to a temp file and run it as a subprocess with resource limits.
"""

import asyncio
import json
import os
import resource
import shutil
import subprocess
import tempfile
from pathlib import Path

from config import (
    EXEC_MAX_CODE_SIZE,
    EXEC_MAX_FILE_SIZE_MB,
    EXEC_MAX_MEMORY_MB,
    EXEC_MAX_QUEUE_DEPTH,
    EXEC_TEMP_DIR,
    EXEC_TIMEOUT,
)
from models.schemas import ExecuteResponse, TestResult
from sandbox.runner_template import build_run_script, build_submit_script
from sandbox.validators import validate_code


_gpu_semaphore = asyncio.Semaphore(1)
_queue_count = 0


def _set_resource_limits():
    """Set resource limits for the subprocess (called in preexec_fn)."""
    # CPU time limit
    resource.setrlimit(resource.RLIMIT_CPU, (EXEC_TIMEOUT, EXEC_TIMEOUT + 5))
    # NOTE: RLIMIT_AS is intentionally NOT set because CUDA libraries
    # require a large virtual address space (often >40GB for mmap).
    # The CPU timeout + subprocess timeout provide sufficient protection.
    # Max file size
    fsize_bytes = EXEC_MAX_FILE_SIZE_MB * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_bytes, fsize_bytes))


def _parse_result(stdout: str, stderr: str, elapsed_ms: float) -> ExecuteResponse:
    """Parse the structured JSON output from the execution."""
    marker = "===RESULT_JSON==="
    if marker in stdout:
        parts = stdout.split(marker)
        user_stdout = parts[0].rstrip()
        try:
            result_data = json.loads(parts[1].strip())
        except (json.JSONDecodeError, IndexError):
            return ExecuteResponse(
                status="success",
                stdout=user_stdout,
                stderr=stderr,
                time_ms=elapsed_ms,
            )

        test_results = None
        if "results" in result_data:
            test_results = [
                TestResult(
                    test_id=r.get("test_id", i + 1),
                    name=r.get("name", f"Test {i + 1}"),
                    passed=r.get("passed", False),
                    time_ms=r.get("time_ms", 0),
                    error=r.get("error"),
                )
                for i, r in enumerate(result_data["results"])
            ]

        return ExecuteResponse(
            status=result_data.get("status", "success"),
            stdout=user_stdout,
            stderr=stderr,
            time_ms=result_data.get("time_ms", elapsed_ms),
            test_results=test_results,
        )

    return ExecuteResponse(
        status="success" if not stderr else "error",
        stdout=stdout.strip(),
        stderr=stderr.strip(),
        time_ms=elapsed_ms,
    )


async def execute_code(code: str) -> ExecuteResponse:
    """Execute user code in run mode (free execution)."""
    validation_error = validate_code(code, EXEC_MAX_CODE_SIZE)
    if validation_error:
        return ExecuteResponse(status="error", stderr=validation_error)

    script = build_run_script(code)
    return await _run_in_sandbox(script)


async def execute_submit(
    code: str,
    test_cases_json: str,
    reference_fn: str,
    entry_function: str,
    tolerance: float = 1e-5,
) -> ExecuteResponse:
    """Execute user code in submit mode (against test cases)."""
    validation_error = validate_code(code, EXEC_MAX_CODE_SIZE)
    if validation_error:
        return ExecuteResponse(status="error", stderr=validation_error)

    script = build_submit_script(
        code, test_cases_json, reference_fn, entry_function, tolerance
    )
    return await _run_in_sandbox(script)


async def _run_in_sandbox(script: str) -> ExecuteResponse:
    """Run a script in a sandboxed subprocess with GPU serialization."""
    global _queue_count

    if _queue_count >= EXEC_MAX_QUEUE_DEPTH:
        return ExecuteResponse(
            status="error",
            stderr="Server is busy. Too many requests in queue. Please try again later.",
        )

    _queue_count += 1
    try:
        async with _gpu_semaphore:
            return await asyncio.get_event_loop().run_in_executor(
                None, _execute_subprocess, script
            )
    finally:
        _queue_count -= 1


def _execute_subprocess(script: str) -> ExecuteResponse:
    """Execute the script in a subprocess with resource limits."""
    os.makedirs(EXEC_TEMP_DIR, exist_ok=True)
    work_dir = tempfile.mkdtemp(dir=EXEC_TEMP_DIR)
    cache_dir = tempfile.mkdtemp(dir=EXEC_TEMP_DIR, prefix="cache_")
    script_path = os.path.join(work_dir, "run.py")

    try:
        with open(script_path, "w") as f:
            f.write(script)

        env = os.environ.copy()
        env["TRITON_CACHE_DIR"] = cache_dir
        env["CUDA_VISIBLE_DEVICES"] = "0"

        import time
        t0 = time.perf_counter()

        result = subprocess.run(
            ["python", script_path],
            capture_output=True,
            text=True,
            timeout=EXEC_TIMEOUT + 5,
            cwd=work_dir,
            env=env,
            preexec_fn=_set_resource_limits,
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

        return _parse_result(result.stdout, result.stderr, elapsed_ms)

    except subprocess.TimeoutExpired:
        return ExecuteResponse(
            status="timeout",
            stderr=f"Execution timed out after {EXEC_TIMEOUT} seconds",
        )
    except Exception as e:
        return ExecuteResponse(status="error", stderr=str(e))
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        shutil.rmtree(cache_dir, ignore_errors=True)
