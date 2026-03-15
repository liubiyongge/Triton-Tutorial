"""Templates for wrapping user code for sandboxed execution."""

RUN_TEMPLATE = '''
import sys
import json
import time as _time

_start = _time.perf_counter()

try:
{user_code}

    _elapsed = _time.perf_counter() - _start
    print("\\n===RESULT_JSON===")
    print(json.dumps({{"status": "success", "time_ms": round(_elapsed * 1000, 2)}}))
except Exception as _e:
    _elapsed = _time.perf_counter() - _start
    print(_e, file=sys.stderr)
    print("\\n===RESULT_JSON===")
    print(json.dumps({{"status": "error", "time_ms": round(_elapsed * 1000, 2), "error": str(_e)}}))
'''

SUBMIT_TEMPLATE = '''
import sys
import json
import time as _time
import torch

{user_code}

_results = []
_test_cases = {test_cases_json}
_ref_fn = {reference_fn}
_entry_fn = {entry_function}
_tolerance = {tolerance}

for _i, _tc in enumerate(_test_cases):
    try:
        _t0 = _time.perf_counter()
        _args = eval(_tc["args_gen"])
        if not isinstance(_args, tuple):
            _args = (_args,)
        _actual = _entry_fn(*_args)
        _expected = _ref_fn(*_args)
        if isinstance(_expected, torch.Tensor):
            _match = torch.allclose(_actual, _expected, atol=_tolerance, rtol=1e-5)
        else:
            _match = _actual == _expected
        _elapsed_tc = _time.perf_counter() - _t0
        if _match:
            _results.append({{"test_id": _i + 1, "name": _tc["name"], "passed": True, "time_ms": round(_elapsed_tc * 1000, 2)}})
        else:
            _results.append({{"test_id": _i + 1, "name": _tc["name"], "passed": False, "time_ms": round(_elapsed_tc * 1000, 2), "error": "Output does not match expected result"}})
    except Exception as _e:
        _results.append({{"test_id": _i + 1, "name": _tc["name"], "passed": False, "time_ms": 0, "error": str(_e)}})

print("\\n===RESULT_JSON===")
print(json.dumps({{"status": "completed", "results": _results}}))
'''


def build_run_script(user_code: str) -> str:
    indented = "\n".join("    " + line for line in user_code.splitlines())
    return RUN_TEMPLATE.format(user_code=indented)


def build_submit_script(
    user_code: str,
    test_cases_json: str,
    reference_fn: str,
    entry_function: str,
    tolerance: float = 1e-5,
) -> str:
    return SUBMIT_TEMPLATE.format(
        user_code=user_code,
        test_cases_json=test_cases_json,
        reference_fn=reference_fn,
        entry_function=entry_function,
        tolerance=tolerance,
    )
