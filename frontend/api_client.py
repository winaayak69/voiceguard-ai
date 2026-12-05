"""Typed HTTP client connecting the Streamlit dashboard to the FastAPI backend."""

from __future__ import annotations

import os
from typing import Any

import httpx


class APIClientError(RuntimeError):
    """Raised when the FastAPI backend returns an error response or is unreachable."""

    def __init__(self, message: str, status_code: int | None = None, code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


class VoiceGuardAPIClient:
    """Synchronous HTTP client for VoiceGuard AI REST endpoints."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout_sec: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        resolved = base_url or os.getenv("VG_API_BASE_URL", "http://localhost:8000")
        self.base_url = resolved.rstrip("/")
        self.timeout_sec = timeout_sec
        self._external_client = client

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        try:
            if self._external_client is not None:
                resp = self._external_client.request(method, url, timeout=self.timeout_sec, **kwargs)
            else:
                with httpx.Client(timeout=self.timeout_sec) as client:
                    resp = client.request(method, url, **kwargs)
        except httpx.TimeoutException as exc:
            raise APIClientError(f"Request to {path} timed out after {self.timeout_sec}s.") from exc
        except httpx.HTTPError as exc:
            raise APIClientError(f"Unable to reach VoiceGuard API at {self.base_url}: {exc}") from exc

        if resp.status_code >= 400:
            code = f"HTTP_{resp.status_code}"
            msg = resp.text
            try:
                body = resp.json()
                if isinstance(body, dict) and "error" in body and isinstance(body["error"], dict):
                    code = str(body["error"].get("code") or code)
                    msg = str(body["error"].get("message") or msg)
                elif isinstance(body, dict) and "detail" in body:
                    msg = str(body["detail"])
            except ValueError:
                pass
            raise APIClientError(msg, status_code=resp.status_code, code=code)

        return resp.json()

    def get_health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def get_metrics(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/metrics")

    def get_policies(self, category: str | None = None) -> dict[str, Any]:
        params = {"category": category} if category else None
        return self._request("GET", "/api/v1/policies", params=params)

    def audit_audio(
        self,
        filename: str,
        content: bytes,
        content_type: str | None = None,
        external_call_id: str | None = None,
        language: str | None = None,
    ) -> dict[str, Any]:
        data: dict[str, str] = {}
        if external_call_id:
            data["external_call_id"] = external_call_id
        if language:
            data["language"] = language
        files = {"file": (filename, content, content_type or "application/octet-stream")}
        return self._request("POST", "/api/v1/audits/audio", files=files, data=data)

    def audit_transcript(
        self,
        transcript: str,
        external_call_id: str | None = None,
        language: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"transcript": transcript}
        if external_call_id:
            payload["external_call_id"] = external_call_id
        if language:
            payload["language"] = language
        return self._request("POST", "/api/v1/audits/transcript", json=payload)

    def audit_structured(
        self,
        turns: list[dict[str, Any]],
        external_call_id: str | None = None,
        language: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"turns": turns}
        if external_call_id:
            payload["external_call_id"] = external_call_id
        if language:
            payload["language"] = language
        return self._request("POST", "/api/v1/audits/structured", json=payload)

    def list_audits(
        self,
        verdict: str | None = None,
        severity: str | None = None,
        category: str | None = None,
        search: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if verdict:
            params["verdict"] = verdict
        if severity:
            params["severity"] = severity
        if category:
            params["category"] = category
        if search:
            params["search"] = search
        return self._request("GET", "/api/v1/audits", params=params)

    def get_audit(self, audit_id: str) -> dict[str, Any]:
        return self._request("GET", f"/api/v1/audits/{audit_id}")

    def submit_batch(
        self,
        records: list[dict[str, Any]],
        job_type: str = "BATCH_UPLOAD",
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/batches",
            json={"job_type": job_type, "records": records},
        )

    def get_batch_status(self, batch_id: str) -> dict[str, Any]:
        return self._request("GET", f"/api/v1/batches/{batch_id}")

    def get_batch_results(
        self,
        batch_id: str,
        verdict: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if verdict:
            params["verdict"] = verdict
        return self._request("GET", f"/api/v1/batches/{batch_id}/results", params=params)
