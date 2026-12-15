from src.providers.copilot_auth import _attach_usage, _CopilotResult, _usage_metadata


def test_usage_reports_cache_read_and_write():
    result = _CopilotResult(
        input_tokens=1200, output_tokens=80, cache_read_tokens=300, cache_write_tokens=50, usage_seen=True,
    )

    assert _usage_metadata(result) == {
        "input_tokens": 1200,
        "output_tokens": 80,
        "total_tokens": 1280,
        "input_token_details": {"cache_read": 300, "cache_creation": 50},
    }


def test_usage_absent_without_usage_event():
    assert _usage_metadata(_CopilotResult()) is None


def test_failure_carries_spent_usage():
    error = RuntimeError("GitHub Copilot SDK error: boom")
    _attach_usage(error, _CopilotResult(input_tokens=900, output_tokens=12, usage_seen=True))

    assert getattr(error, "usage_metadata") == {"input_tokens": 900, "output_tokens": 12, "total_tokens": 912}


def test_failure_keeps_existing_usage():
    error = TimeoutError()
    setattr(error, "usage_metadata", {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2})
    _attach_usage(error, _CopilotResult(input_tokens=900, output_tokens=12, usage_seen=True))

    assert getattr(error, "usage_metadata")["total_tokens"] == 2
