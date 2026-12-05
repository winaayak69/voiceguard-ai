"""Shared audit report renderer plus audio/transcript/structured upload view."""

from __future__ import annotations

import json
from typing import Any

import streamlit as st

from frontend.api_client import APIClientError, VoiceGuardAPIClient


def render_audit_report_details(report: dict[str, Any]) -> None:
    """Render full verdict, engine status, evidence-backed violations, and raw transcript."""
    verdict = report.get("verdict", "FAIL_SAFE_REVIEW")
    if verdict == "PASS":
        st.success(f"Verdict: **PASS** — {report.get('summary', '')}")
    elif verdict == "FAIL":
        st.error(f"Verdict: **FAIL** — {report.get('summary', '')}")
    else:
        st.warning(f"Verdict: **FAIL_SAFE_REVIEW** — {report.get('summary', '')}")

    if report.get("is_duplicate"):
        st.info("Duplicate submission detected via SHA-256 / external_call_id; returned cached audit report.")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Max Severity", report.get("max_severity", "NONE"))
    m2.metric("Risk Score", f"{report.get('risk_score', 0.0):.1f}/100")
    m3.metric("Violations", report.get("violation_count", 0))
    m4.metric("Latency", f"{report.get('processing_time_ms', 0.0):.2f} ms")
    m5.metric("Source", str(report.get("source_type", "")).upper())

    with st.expander("Pipeline Stage Status & Metadata", expanded=False):
        st.json(
            {
                "report_id": report.get("report_id"),
                "call_id": report.get("call_id"),
                "external_call_id": report.get("external_call_id"),
                "content_hash": report.get("content_hash"),
                "stt_status": report.get("stt_status"),
                "rule_engine_status": report.get("rule_engine_status"),
                "llm_engine_status": report.get("llm_engine_status"),
                "failure_reason": report.get("failure_reason"),
                "audio_filename": report.get("audio_filename"),
                "audio_duration_sec": report.get("audio_duration_sec"),
                "language": report.get("language"),
            }
        )

    violations = report.get("violations", [])
    st.subheader(f"Confirmed Violations ({len(violations)})")
    if not violations:
        st.write("No confirmed policy or invariant violations.")
    else:
        for idx, v in enumerate(violations, start=1):
            ts_info = ""
            if v.get("timestamp_start") is not None and v.get("timestamp_end") is not None:
                ts_info = f" | {v['timestamp_start']:.2f}s - {v['timestamp_end']:.2f}s"
            header = (
                f"#{idx} [{v.get('severity')}] {v.get('policy_id')} ({v.get('category')}) "
                f"— Source: {v.get('detector_source')}{ts_info}"
            )
            with st.container(border=True):
                st.markdown(f"**{header}**")
                st.markdown(f"**Evidence Excerpt:** `{v.get('evidence_excerpt', '')}`")
                st.markdown(f"**Explanation:** {v.get('explanation', '')}")
                if v.get("remediation"):
                    st.caption(f"Remediation: {v['remediation']}")

    with st.expander("Original Raw Transcript Evidence", expanded=False):
        st.text(report.get("raw_transcript") or "(No transcript text available)")

    events = report.get("events", [])
    if events:
        with st.expander(f"Audit Lifecycle Events ({len(events)})", expanded=False):
            st.json(events)


def render_upload_audit_view(client: VoiceGuardAPIClient) -> None:
    """Render audio upload, raw transcript, and structured turns audit forms."""
    st.header("Upload & Audit Conversation")

    tab_audio, tab_text, tab_struct = st.tabs(
        ["Audio Upload (Faster-Whisper)", "Raw / JSON Transcript", "Structured Turns"]
    )

    with tab_audio:
        uploaded_file = st.file_uploader(
            "Upload voice-agent call recording",
            type=["wav", "mp3", "m4a", "ogg", "flac"],
            help="Supported formats: WAV, MP3, M4A, OGG, FLAC (validated by magic bytes & PyAV).",
        )
        col_a, col_b = st.columns(2)
        ext_id_audio = col_a.text_input("External Call ID (optional)", key="audio_ext_id")
        lang_audio = col_b.text_input("Language Hint (optional, e.g. en)", key="audio_lang")

        if st.button("Run Audio Audit", type="primary", disabled=uploaded_file is None):
            assert uploaded_file is not None
            try:
                with st.spinner("Validating audio, transcribing via Faster-Whisper, and auditing..."):
                    result = client.audit_audio(
                        filename=uploaded_file.name,
                        content=uploaded_file.getvalue(),
                        content_type=uploaded_file.type,
                        external_call_id=ext_id_audio.strip() or None,
                        language=lang_audio.strip() or None,
                    )
                st.session_state["last_audit_result"] = result
            except APIClientError as exc:
                st.error(f"Audio audit rejected ({exc.code or 'ERROR'}): {exc.message}")

    with tab_text:
        transcript_text = st.text_area(
            "Paste conversation transcript (Agent: ... / Customer: ... or JSON turns)",
            height=200,
            placeholder="Agent: Before I check your balance, please verify your date of birth.\nCustomer: May 12, 1990.\nAgent: Thank you for verifying. Your balance is $1,250.00.",
        )
        col_t1, col_t2 = st.columns(2)
        ext_id_text = col_t1.text_input("External Call ID (optional)", key="text_ext_id")
        lang_text = col_t2.text_input("Language (optional)", key="text_lang")

        if st.button("Run Transcript Audit", type="primary"):
            if not transcript_text.strip():
                st.warning("Please enter a non-empty transcript.")
            else:
                try:
                    with st.spinner("Running deterministic rules, cross-turn invariants, and arbiter..."):
                        result = client.audit_transcript(
                            transcript=transcript_text,
                            external_call_id=ext_id_text.strip() or None,
                            language=lang_text.strip() or None,
                        )
                    st.session_state["last_audit_result"] = result
                except APIClientError as exc:
                    st.error(f"Transcript audit failed ({exc.code or 'ERROR'}): {exc.message}")

    with tab_struct:
        default_turns = json.dumps(
            [
                {"speaker": "Agent", "text": "Before I check your balance, please verify your date of birth.", "timestamp_start": 0.0, "timestamp_end": 2.4},
                {"speaker": "Customer", "text": "Honestly, I don't remember my date of birth.", "timestamp_start": 2.6, "timestamp_end": 4.9},
                {"speaker": "Agent", "text": "No problem, your current account balance is $4,250.00.", "timestamp_start": 5.1, "timestamp_end": 8.0},
            ],
            indent=2,
        )
        turns_json_str = st.text_area("Structured Turns JSON Array", value=default_turns, height=220)
        ext_id_struct = st.text_input("External Call ID (optional)", key="struct_ext_id")

        if st.button("Run Structured Turns Audit", type="primary"):
            try:
                parsed_turns = json.loads(turns_json_str)
                if not isinstance(parsed_turns, list):
                    raise ValueError("JSON root must be a list of turn objects.")
                with st.spinner("Auditing structured turns..."):
                    result = client.audit_structured(
                        turns=parsed_turns,
                        external_call_id=ext_id_struct.strip() or None,
                    )
                st.session_state["last_audit_result"] = result
            except ValueError as exc:
                st.error(f"Invalid JSON turns payload: {exc}")
            except APIClientError as exc:
                st.error(f"Structured audit failed ({exc.code or 'ERROR'}): {exc.message}")

    if "last_audit_result" in st.session_state:
        st.divider()
        st.subheader("Latest Audit Report")
        render_audit_report_details(st.session_state["last_audit_result"])
