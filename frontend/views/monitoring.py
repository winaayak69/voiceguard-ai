"""Overview & live monitoring dashboard view."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from frontend.api_client import APIClientError, VoiceGuardAPIClient

_VERDICT_COLORS = {
    "PASS": "#16a34a",
    "FAIL": "#dc2626",
    "FAIL_SAFE_REVIEW": "#d97706",
}

_SEVERITY_COLORS = {
    "NONE": "#64748b",
    "LOW": "#3b82f6",
    "MEDIUM": "#f59e0b",
    "HIGH": "#ea580c",
    "CRITICAL": "#b91c1c",
}


def render_monitoring_view(client: VoiceGuardAPIClient) -> None:
    """Render live KPIs, verdict distribution, severity, and category charts."""
    st.header("Safety & Invariant Monitoring")
    st.caption("Real-time metrics queried directly from the FastAPI audit store.")

    if st.button("Refresh Metrics", key="refresh_metrics_btn"):
        st.rerun()

    try:
        with st.spinner("Loading live audit metrics..."):
            metrics = client.get_metrics()
    except APIClientError as exc:
        st.error(f"Failed to load metrics ({exc.code or 'API_ERROR'}): {exc.message}")
        return

    verdicts = metrics.get("verdict_counts", {})
    total_calls = metrics.get("total_calls", 0)
    pass_count = verdicts.get("PASS", 0)
    fail_count = verdicts.get("FAIL", 0)
    fs_count = verdicts.get("FAIL_SAFE_REVIEW", 0)

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Total Calls", f"{total_calls:,}")
    c2.metric("PASS", f"{pass_count:,}")
    c3.metric("FAIL", f"{fail_count:,}")
    c4.metric("FAIL_SAFE_REVIEW", f"{fs_count:,}")
    c5.metric("Total Violations", f"{metrics.get('total_violations', 0):,}")
    c6.metric("Duplicates Blocked", f"{metrics.get('duplicate_attempts_blocked', 0):,}")

    st.caption(
        f"Average Processing Latency: **{metrics.get('avg_processing_time_ms', 0.0):.2f} ms** "
        f"| Total Reports: **{metrics.get('total_reports', 0):,}**"
    )

    if total_calls == 0:
        st.info("No calls have been audited yet. Submit an audio file, transcript, or batch to view charts.")
        return

    col_left, col_mid, col_right = st.columns(3)

    with col_left:
        st.subheader("Verdict Distribution")
        if verdicts:
            df_v = pd.DataFrame(
                [{"Verdict": k, "Count": v} for k, v in verdicts.items()]
            )
            fig_v = px.pie(
                df_v,
                names="Verdict",
                values="Count",
                color="Verdict",
                color_discrete_map=_VERDICT_COLORS,
                hole=0.45,
            )
            fig_v.update_layout(margin=dict(t=20, b=20, l=10, r=10), height=320)
            st.plotly_chart(fig_v, use_container_width=True)
        else:
            st.write("No verdict data.")

    with col_mid:
        st.subheader("Max Severity Breakdown")
        severities = metrics.get("severity_counts", {})
        if severities:
            order = ["CRITICAL", "HIGH", "MEDIUM", "LOW", "NONE"]
            df_s = pd.DataFrame(
                [
                    {"Severity": s, "Reports": severities[s]}
                    for s in order
                    if s in severities
                ]
            )
            fig_s = px.bar(
                df_s,
                x="Severity",
                y="Reports",
                color="Severity",
                color_discrete_map=_SEVERITY_COLORS,
            )
            fig_s.update_layout(showlegend=False, margin=dict(t=20, b=20, l=10, r=10), height=320)
            st.plotly_chart(fig_s, use_container_width=True)
        else:
            st.write("No severity data.")

    with col_right:
        st.subheader("Violations by Policy Category")
        cats = metrics.get("category_counts", {})
        if cats:
            df_c = pd.DataFrame(
                [{"Category": k, "Violations": v} for k, v in cats.items()]
            ).sort_values("Violations", ascending=True)
            fig_c = px.bar(
                df_c,
                x="Violations",
                y="Category",
                orientation="h",
                color="Category",
            )
            fig_c.update_layout(showlegend=False, margin=dict(t=20, b=20, l=10, r=10), height=320)
            st.plotly_chart(fig_c, use_container_width=True)
        else:
            st.info("Zero violations recorded across audited calls.")
