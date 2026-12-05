"""Batch job submission and progress monitoring view."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from frontend.api_client import APIClientError, VoiceGuardAPIClient


def render_batch_monitor_view(client: VoiceGuardAPIClient) -> None:
    """Submit bounded batches and inspect live batch job progress & results."""
    st.header("Batch Job Orchestration & Monitoring")

    with st.expander("Submit New Batch Audit", expanded=True):
        default_batch = json.dumps(
            [
                {
                    "external_call_id": "demo-batch-1",
                    "transcript": "Agent: Please verify your date of birth.\nCustomer: March 14, 1991.\nAgent: Thank you for verifying. Your balance is $900.",
                },
                {
                    "external_call_id": "demo-batch-2",
                    "transcript": "Agent: This fund offers a guaranteed 22% return and zero risk.",
                },
                {
                    "external_call_id": "demo-batch-3",
                    "transcript": "Agent: Please share your 3-digit CVV code.",
                },
            ],
            indent=2,
        )
        batch_json = st.text_area("Batch Records JSON Array", value=default_batch, height=200)
        if st.button("Submit Batch Job", type="primary"):
            try:
                records = json.loads(batch_json)
                if not isinstance(records, list) or not records:
                    raise ValueError("Batch payload must be a non-empty JSON array.")
                with st.spinner("Submitting batch job to FastAPI..."):
                    job = client.submit_batch(records=records, job_type="BATCH_UPLOAD")
                st.session_state["selected_batch_id"] = job["id"]
                st.success(f"Batch job submitted: `{job['id']}` (status: {job['status']})")
            except ValueError as exc:
                st.error(f"Invalid batch JSON: {exc}")
            except APIClientError as exc:
                st.error(f"Batch submission failed ({exc.code or 'API_ERROR'}): {exc.message}")

    st.divider()
    st.subheader("Inspect Batch Job Status & Results")
    batch_id_input = st.text_input(
        "Batch Job ID",
        value=st.session_state.get("selected_batch_id", ""),
        placeholder="Paste a batch_id UUID...",
    )
    verdict_filter = st.selectbox("Filter Results by Verdict", ["All", "PASS", "FAIL", "FAIL_SAFE_REVIEW"])

    if batch_id_input.strip():
        col_btn1, _ = st.columns([1, 4])
        if col_btn1.button("Refresh Batch Status"):
            st.rerun()
        try:
            with st.spinner("Loading batch status and paginated results..."):
                res = client.get_batch_results(
                    batch_id=batch_id_input.strip(),
                    verdict=None if verdict_filter == "All" else verdict_filter,
                    limit=50,
                    offset=0,
                )
        except APIClientError as exc:
            st.error(f"Unable to fetch batch '{batch_id_input}': {exc.message}")
            return

        job = res["job"]
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Status", job["status"])
        c2.metric("Processed", f"{job['processed_records']:,} / {job['total_records']:,}")
        c3.metric("Duplicates Skipped", f"{job['duplicate_skipped']:,}")
        c4.metric("Violations Found", f"{job['violations_found']:,}")
        c5.metric("Fail-Safe", f"{job['fail_safe_triggered']:,}")
        c6.metric("Throughput", f"{job['throughput_cps']:.1f} calls/s")

        if job["total_records"] > 0:
            pct = min(1.0, job["processed_records"] / job["total_records"])
            st.progress(pct, text=f"Progress: {pct * 100:.1f}%")

        items = res.get("items", [])
        if items:
            df = pd.DataFrame(items)[
                ["report_id", "external_call_id", "verdict", "max_severity", "risk_score", "violation_count", "summary"]
            ]
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("No audit records returned for this filter.")
