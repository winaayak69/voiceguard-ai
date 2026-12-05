"""VoiceGuard AI Streamlit Monitoring Dashboard entrypoint."""

from __future__ import annotations

import os

import streamlit as st

from frontend.api_client import APIClientError, VoiceGuardAPIClient
from frontend.views.audit_history import render_audit_history_view
from frontend.views.batch_monitor import render_batch_monitor_view
from frontend.views.monitoring import render_monitoring_view
from frontend.views.policy_explorer import render_policy_explorer_view
from frontend.views.upload_audit import render_upload_audit_view

st.set_page_config(
    page_title="VoiceGuard AI — Safety & Invariant Monitor",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    st.sidebar.title("VoiceGuard AI")
    st.sidebar.caption("AI Voice Agent Safety & Invariant Verification")

    api_url = st.sidebar.text_input(
        "FastAPI Backend URL",
        value=os.getenv("VG_API_BASE_URL", "http://localhost:8000"),
    )
    client = VoiceGuardAPIClient(base_url=api_url)

    try:
        health = client.get_health()
        st.sidebar.success(
            f"API: {health.get('status', 'healthy').upper()} | "
            f"Policies: {health.get('policies_loaded', 0)} | "
            f"STT: {health.get('whisper_model_size', 'base')}"
        )
    except APIClientError as exc:
        st.sidebar.error(f"API Unreachable: {exc.message}")

    page = st.sidebar.radio(
        "Navigation",
        [
            "Overview & Monitoring",
            "Upload & Audit",
            "Audit History",
            "Batch Monitoring",
            "Policy Explorer",
        ],
    )

    if page == "Overview & Monitoring":
        render_monitoring_view(client)
    elif page == "Upload & Audit":
        render_upload_audit_view(client)
    elif page == "Audit History":
        render_audit_history_view(client)
    elif page == "Batch Monitoring":
        render_batch_monitor_view(client)
    else:
        render_policy_explorer_view(client)


if __name__ == "__main__":
    main()
