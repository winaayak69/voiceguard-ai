"""Active YAML policy & invariant explorer view."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.api_client import APIClientError, VoiceGuardAPIClient


def render_policy_explorer_view(client: VoiceGuardAPIClient) -> None:
    """Display active policies loaded by the FastAPI backend."""
    st.header("Active Safety & Invariant Policies")

    try:
        with st.spinner("Loading active policy registry..."):
            data = client.get_policies()
    except APIClientError as exc:
        st.error(f"Unable to load policies ({exc.code or 'API_ERROR'}): {exc.message}")
        return

    categories = ["All"] + data.get("categories", [])
    selected_cat = st.selectbox("Filter by Category", categories)
    policies = data.get("policies", [])
    if selected_cat != "All":
        policies = [p for p in policies if p["category"] == selected_cat]

    st.caption(f"Showing {len(policies)} active policies.")
    if policies:
        df = pd.DataFrame(policies)[
            ["id", "name", "category", "severity", "detector_type", "speaker_scope", "description"]
        ]
        st.dataframe(df, use_container_width=True, hide_index=True)
