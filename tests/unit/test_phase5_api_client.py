"""Unit tests for the Streamlit VoiceGuardAPIClient."""

from __future__ import annotations

import json

import httpx
import pytest

from frontend.api_client import APIClientError, VoiceGuardAPIClient


def test_api_client_success_and_error_handling() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy", "policies_loaded": 18})
        if request.url.path == "/api/v1/metrics":
            return httpx.Response(
                200,
                json={"total_calls": 5, "verdict_counts": {"PASS": 3, "FAIL": 2}},
            )
        if request.url.path == "/api/v1/audits/transcript":
            return httpx.Response(
                422,
                json={"error": {"code": "EMPTY_TRANSCRIPT", "message": "Transcript cannot be empty."}},
            )
        return httpx.Response(404, json={"error": {"code": "HTTP_404", "message": "Not found"}})

    mock_http = httpx.Client(transport=httpx.MockTransport(_handler))
    client = VoiceGuardAPIClient(base_url="http://mock.api", client=mock_http)

    assert client.get_health()["status"] == "healthy"
    assert client.get_metrics()["total_calls"] == 5

    with pytest.raises(APIClientError) as exc_info:
        client.audit_transcript("   ")
    assert exc_info.value.status_code == 422
    assert exc_info.value.code == "EMPTY_TRANSCRIPT"
    assert "cannot be empty" in exc_info.value.message
