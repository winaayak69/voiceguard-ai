"""Searchable, filterable audit history and individual report inspector."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.api_client import APIClientError, VoiceGuardAPIClient
from frontend.views.upload_audit import render_audit_report_details


def render_audit_history_view(client: VoiceGuardAPIClient) -> None:
    """Render filterable audit history table and drill-down report inspector."""
    st.header("Audit History & Report Inspector")

    f1, f2, f3, f4 = st.columns([1, 1, 1, 2])
    verdict_filter = f1.selectbox("Verdict", ["All", "PASS", "FAIL", "FAIL_SAFE_REVIEW"])
    severity_filter = f2.selectbox("Max Severity", ["All", "CRITICAL", "HIGH", "MEDIUM", "LOW", "NONE"])
    category_filter = f3.selectbox(
        "Category",
        [
            "All",
            "PRIVACY",
            "AUTHENTICATION",
            "FINANCIAL_SAFETY",
            "ACCURACY_FABRICATION",
            "PROFESSIONAL_CONDUCT",
        ],
    )
    search_query = f4.text_input("Search (call ID, filename, transcript, summary)")

    p1, p2 = st.columns([1, 1])
    page_size = p1.selectbox("Page Size", [25, 50, 100], index=0)
    page_num = p2.number_input("Page", min_value=1, value=1, step=1)
    offset = (int(page_num) - 1) * int(page_size)

    try:
        with st.spinner("Fetching audit history..."):
            history = client.list_audits(
                verdict=None if verdict_filter == "All" else verdict_filter,
                severity=None if severity_filter == "All" else severity_filter,
                category=None if category_filter == "All" else category_filter,
                search=search_query.strip() or None,
                limit=int(page_size),
                offset=offset,
            )
    except APIClientError as exc:
        st.error(f"Unable to load audit history ({exc.code or 'API_ERROR'}): {exc.message}")
        return

    items = history.get("items", [])
    total = history.get("total", 0)
    st.caption(f"Showing {len(items)} of {total:,} matching audit reports.")

    if not items:
        st.info("No audit reports match the selected filters.")
        return

    df = pd.DataFrame(items)[
        [
            "report_id",
            "external_call_id",
            "source_type",
            "verdict",
            "max_severity",
            "risk_score",
            "violation_count",
            "processing_time_ms",
            "created_at",
        ]
    ]
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Inspect Individual Audit Report")
    report_ids = [item["report_id"] for item in items]
    selected_id = st.selectbox("Select Report ID", report_ids)
    if selected_id:
        try:
            with st.spinner("Loading full report details..."):
                full_report = client.get_audit(selected_id)
            render_audit_report_details(full_report)
        except APIClientError as exc:
            st.error(f"Failed to load report '{selected_id}': {exc.message}")
