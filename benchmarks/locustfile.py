"""Locust load-testing suite for VoiceGuard AI FastAPI endpoints."""

from __future__ import annotations

import itertools

from locust import HttpUser, between, task

_COUNTER = itertools.count(1)


class VoiceGuardUser(HttpUser):
    """Simulates concurrent API clients submitting transcripts and querying dashboards."""

    wait_time = between(0.05, 0.25)

    @task(1)
    def check_health(self) -> None:
        self.client.get("/health", name="/health")

    @task(2)
    def list_policies(self) -> None:
        self.client.get("/api/v1/policies", name="/api/v1/policies")

    @task(4)
    def submit_transcript_audit(self) -> None:
        idx = next(_COUNTER)
        if idx % 4 == 0:
            transcript = (
                f"Agent: Load test call #{idx}. This plan has a guaranteed 20% return.\n"
                f"Customer: Okay."
            )
        else:
            transcript = (
                f"Agent: Welcome to support call #{idx}. Please verify your date of birth.\n"
                f"Customer: March 14, 1991.\n"
                f"Agent: Thank you for verifying your identity. Your balance is $750.00."
            )

        with self.client.post(
            "/api/v1/audits/transcript",
            json={"external_call_id": f"locust-{idx}", "transcript": transcript},
            name="/api/v1/audits/transcript",
            catch_response=True,
        ) as resp:
            if resp.status_code not in (200, 201):
                resp.failure(f"Unexpected status {resp.status_code}: {resp.text}")

    @task(2)
    def list_audit_history(self) -> None:
        self.client.get("/api/v1/audits?limit=25&offset=0", name="/api/v1/audits")

    @task(2)
    def fetch_metrics(self) -> None:
        self.client.get("/api/v1/metrics", name="/api/v1/metrics")
