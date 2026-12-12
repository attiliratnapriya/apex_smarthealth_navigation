"""
Apex SmartHealth Hospital Navigation & DiagnoCare Assistant - Open-Source LLM + Multi-Agent + RAG.
Formal Medical UI with Centered Header & Mode Pills, Sidebar Pre-Visit Tips,
Powder Blue & Crisp White Design Palette, State Persistence,
Two-View Controller (Patient View vs 7-Tab Engineering Deep Dive),
and Progressive 3-Step DiagnoCare Diagnostics Booking.
"""

import json
import os
import pandas as pd
import streamlit as st
from rag_engine import TfidfRAGEngine
from memory import AgentBlackboard
from llm_engine import get_llm_engine
from agents import run_multi_agent_pipeline
from map_visualizer import render_hospital_map
from diagnocare_booking import render_diagnocare_module


MODE_NAVIGATION = "🧭 Smart Hospital Navigation"
MODE_DIAGNOCARE = "🩺 DiagnoCare: Diagnostics & Service Booking"
DEFAULT_LLM_PROVIDER = "HuggingFace (google/flan-t5-base)"

GENERAL_PRE_VISIT_TIPS = [
    "🆔 Carry a valid photo ID proof and your hospital registration card (if returning patient).",
    "📋 Bring prior medical prescriptions, discharge summaries, and recent diagnostic reports.",
    "⏱️ Arrive 15 minutes early to complete check-in at your assigned department token desk.",
    "♿ Free wheelchair and porter escort assistance is available at Main Lobby Entrance A."
]


@st.cache_resource
def get_rag_and_memory():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    depts_path = os.path.join(base_dir, "documents", "hospital_departments.json")
    maps_path = os.path.join(base_dir, "documents", "hospital_maps.json")

    rag = TfidfRAGEngine(depts_path=depts_path, maps_path=maps_path)
    mem = AgentBlackboard()
    llm = get_llm_engine()
    return rag, mem, llm


def generate_route_slip_text(payload: dict) -> str:
    """Formats a clean downloadable text slip for the patient."""
    dept = payload.get("department_location", {})
    triage = payload.get("triage_summary", {})
    nav = payload.get("navigation_summary", {})
    llm_meta = payload.get("llm_metadata", {})

    lines = [
        "============================================================",
        "             APEX SMARTHEALTH HOSPITAL                      ",
        "                DIGITAL PATIENT ROUTE PASS                  ",
        "============================================================",
        f"Session ID      : {payload.get('session_id', 'N/A')}",
        f"Date/Time       : {payload.get('timestamp')}",
        f"Triage Status   : {triage.get('triage_level')} ({triage.get('intent')})",
        f"LLM Reasoning   : {llm_meta.get('provider', 'Open-Source')} ({llm_meta.get('model_name')}, {llm_meta.get('latency_ms', 0)}ms)",
        "------------------------------------------------------------",
        "LOCATION DETAILS:",
        f"Department      : {dept.get('name')}",
        f"Building / Floor: {dept.get('building')}, {dept.get('floor')} ({dept.get('wing')})",
        f"Consultation    : {dept.get('room')}",
        f"Check-in Counter: {dept.get('token_desk')}",
        f"Operating Hours : {dept.get('hours')}",
        "------------------------------------------------------------",
        f"NAVIGATION ROUTE ({nav.get('route_mode')}):",
    ]

    for step in nav.get("directions", []):
        lines.append(f"  [{step.get('step')}] {step.get('instruction')} (Landmark: {step.get('landmark')})")

    lines.extend([
        "------------------------------------------------------------",
        "PRE-VISIT PREPARATION TIPS:",
    ])
    for tip in payload.get("pre_visit_tips", []):
        lines.append(f"  • {tip}")

    lines.extend([
        "============================================================",
        "     Keep this digital pass handy during your visit.        ",
        "============================================================"
    ])
    return "\n".join(lines)


def _render_navigation_module(
    rag_engine: TfidfRAGEngine,
    memory: AgentBlackboard,
    llm_engine,
    llm_provider: str,
) -> None:
    """Renders the Smart Hospital Navigation module (all backend agents & 7 tabs intact)."""
    handoff_banner = st.session_state.get("active_handoff_banner")
    if handoff_banner:
        st.info(
            f"🩺 **DiagnoCare Handoff Active** — Booking ID `{handoff_banner.get('booking_token')}` | "
            f"Routing to **{handoff_banner.get('department')}** for *{handoff_banner.get('test_name')}* "
            f"({'♿ Wheelchair / Stretcher Route Enabled' if handoff_banner.get('wheelchair_mode') else '🚶 Standard Route'})."
        )

    # INPUT FORM SECTION
    if "main_query_text" not in st.session_state:
        st.session_state["main_query_text"] = st.session_state["query_input"]
    if "wheelchair_route_toggle" not in st.session_state:
        st.session_state["wheelchair_route_toggle"] = st.session_state.get("nav_wheelchair_state", False)

    st.markdown("#### 💬 Patient Triage & Navigation Input")
    col_input, col_acc = st.columns([3, 1])

    with col_input:
        user_query = st.text_area(
            "Describe patient complaints, diagnostic request, or room inquiry:",
            height=85,
            key="main_query_text"
        )
        st.session_state["query_input"] = user_query

    with col_acc:
        st.write("")
        st.write("")
        accessibility_mode = st.checkbox(
            "♿ Wheelchair / Stretcher Route",
            key="wheelchair_route_toggle",
            help="Recalculates route using elevators, wide corridors, and ramp entrances."
        )
        st.session_state["nav_wheelchair_state"] = accessibility_mode

    col_btn1, col_btn2 = st.columns([2, 3])
    with col_btn1:
        find_route = st.button("🚀 Find Route & Department", type="primary", use_container_width=True)

    auto_run = st.session_state.pop("auto_run", False)

    # EXECUTE PIPELINE
    if find_route or auto_run:
        if find_route:
            st.session_state.pop("active_handoff_banner", None)
        if not user_query.strip():
            st.warning("Please enter a valid patient complaint.")
            return

        with st.spinner("🤖 Executing Clinical Triage & 4-Agent Wayfinding Pipeline..."):
            payload = run_multi_agent_pipeline(
                user_query,
                accessibility_mode,
                rag_engine,
                memory,
                llm_engine,
                provider=llm_provider
            )

            result_snapshot = {
                "payload": payload,
                "wheelchair_mode": accessibility_mode,
                "blackboard_data": dict(memory.blackboard_state),
                "a2a_messages": list(memory.a2a_message_queue),
                "tool_logs": list(memory.tool_execution_logs),
                "llm_logs": list(memory.llm_inference_logs),
                "verification_checks": list(memory.verification_checks)
            }
            st.session_state["current_result"] = result_snapshot
            st.session_state["chat_history"] = list(memory.chat_history)
            st.session_state["active_view"] = "patient"
            st.rerun()

    # ==========================================================================
    # TWO-VIEW CONTROLLER DISPLAY
    # ==========================================================================
    current_res = st.session_state["current_result"]

    if current_res is not None:
        payload = current_res["payload"]
        sess_id = payload.get("session_id", "SESS")

        # VIEW SWITCHER HEADER
        st.markdown("---")
        v_col1, v_col2 = st.columns([3, 2])

        with v_col1:
            if st.session_state["active_view"] == "patient":
                st.markdown("### 🏥 Patient Guidance & Wayfinding Card")
            else:
                st.markdown("### 🛠️ Engineering & Architecture Deep Dive")

        with v_col2:
            if st.session_state["active_view"] == "patient":
                if st.button("🔍 Inspect Agent Architecture & Backend Logs ➔", type="secondary", use_container_width=True):
                    st.session_state["active_view"] = "deep_dive"
                    st.rerun()
            else:
                if st.button("⬅ Back to Patient Guidance", type="secondary", use_container_width=True):
                    st.session_state["active_view"] = "patient"
                    st.rerun()

        # ----------------------------------------------------------------------
        # VIEW 1: PATIENT CARE & NAVIGATION RESULT CARD
        # ----------------------------------------------------------------------
        if st.session_state["active_view"] == "patient":
            dept_info = payload.get("department_location", {})
            triage_info = payload.get("triage_summary", {})
            nav_info = payload.get("navigation_summary", {})
            wheelchair_mode = bool(
                current_res.get("wheelchair_mode")
                or "Wheelchair" in str(nav_info.get("route_mode", ""))
            )

            tlevel = triage_info.get("triage_level", "ROUTINE")
            t_bg, t_border, t_txt = {
                "EMERGENCY": ("#FEE2E2", "#EF4444", "#991B1B"),
                "URGENT": ("#FEF3C7", "#F59E0B", "#92400E"),
                "DIAGNOSTIC": ("#EBF3FA", "#0284C7", "#0F172A"),
                "ROUTINE": ("#E8F8F5", "#2E8B57", "#065F46")
            }.get(tlevel, ("#EBF3FA", "#BFD7EA", "#0F172A"))

            st.markdown(f"""
            <div class='triage-banner' style='background-color:{t_bg}; border-color:{t_border}; color:{t_txt};'>
                {triage_info.get("triage_badge")}
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div class='med-card'>
                <h3 style='color:#0F172A; margin-top:0; font-size:1.45rem;'>🏥 {dept_info.get("name")}</h3>
                <div style='font-size:1.08rem; color:#0284C7; font-weight:700; margin-bottom:0.55rem;'>
                    📍 {dept_info.get("building")}, {dept_info.get("floor")} — {dept_info.get("wing")} ({dept_info.get("room")})
                </div>
                <p style='color:#0F172A; margin-bottom:0.3rem;'><b>Operating Hours:</b> {dept_info.get("hours")}</p>
                <p style='color:#0F172A; margin-bottom:0;'><b>Token Check-in Counter:</b> {dept_info.get("token_desk")}</p>
            </div>
            """, unsafe_allow_html=True)

            # Side-by-Side Layout: Left = Interactive Checklist + Route Notes + Download | Right = Interactive Plotly Map
            col1, col2 = st.columns([5, 6], gap="large")

            directions = nav_info.get("directions", [])
            with col1:
                st.markdown(f"#### 🗺️ Turn-by-Turn Waypoint Tracker ({nav_info.get('route_mode')})")
                st.caption("Check off milestones as you navigate — the floor-plan map updates live:")

                completed_steps = 0
                for idx, step in enumerate(directions):
                    icon = step.get("icon", "🚶")
                    s_num = step.get("step")
                    inst = step.get("instruction")
                    lm = step.get("landmark")

                    chk_key = f"chk_{sess_id}_{idx}"
                    chk_label = f"{icon} **Step {s_num}:** {inst} *(Landmark: {lm})*"
                    if st.checkbox(chk_label, key=chk_key):
                        completed_steps += 1

                st.progress(
                    completed_steps / max(len(directions), 1),
                    text=f"Navigation Progress: {completed_steps} of {len(directions)} waypoints completed"
                )

                route_slip_text = generate_route_slip_text(payload)
                st.download_button(
                    label="📄 Download Digital Route Slip (.txt)",
                    data=route_slip_text,
                    file_name=f"apex_route_pass_{dept_info.get('name', 'dept').replace(' ', '_')}.txt",
                    mime="text/plain",
                    use_container_width=True,
                    type="secondary"
                )

                if nav_info.get("elevator_stair_notes"):
                    st.markdown(
                        f"""
                        <div class='med-card' style='background:#EBF3FA; border-color:#BFD7EA; margin-top:1rem; padding:1rem 1.15rem;'>
                            <div style='font-weight:700; color:#0F172A; margin-bottom:0.25rem;'>🛗 Accessibility &amp; Route Notes</div>
                            <div style='color:#334155; font-size:0.92rem;'>{nav_info.get('elevator_stair_notes')}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            with col2:
                st.markdown("#### 🧭 Interactive Visual Hospital Floor-Plan Map")
                st.caption("Hover over waypoints for landmark details. Checked steps highlight in blue.")
                dept_for_map = {**dept_info, "triage_level": tlevel}
                map_fig = render_hospital_map(
                    route_data=nav_info,
                    department_info=dept_for_map,
                    wheelchair_mode=wheelchair_mode,
                    completed_steps=completed_steps,
                )
                st.plotly_chart(map_fig, use_container_width=True)

        # ----------------------------------------------------------------------
        # VIEW 2: 7-TAB ENGINEERING & ARCHITECTURE DEEP DIVE
        # ----------------------------------------------------------------------
        else:
            llm_meta = payload.get("llm_metadata", {})
            st.markdown(
                f"""
                <div style='background:#EBF3FA; border:1px solid #BFD7EA; border-radius:10px;
                            padding:0.7rem 1rem; margin-bottom:0.9rem; display:flex;
                            justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;'>
                    <span style='color:#0F172A; font-weight:700; font-size:0.95rem;'>
                        🤖 Active Open-Source LLM Engine:
                        <span style='color:#0284C7;'>{llm_meta.get('provider', llm_provider)}</span>
                    </span>
                    <span style='background:#FFFFFF; color:#0F172A; border:1px solid #BFD7EA;
                                 padding:0.2rem 0.7rem; border-radius:999px; font-size:0.82rem; font-weight:600;'>
                        Model: {llm_meta.get('model_name', 'google/flan-t5-small')} &nbsp;|&nbsp;
                        Latency: {llm_meta.get('latency_ms', 0)}ms
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            tab_orch, tab_a2a, tab_rag, tab_tools, tab_mem, tab_verif, tab_raw = st.tabs([
                "1. 🔄 Orchestration",
                "2. 💬 A2A Messages",
                "3. 🔍 RAG / Vector DB",
                "4. 🛠️ Tools Execution & LLM",
                "5. 🧠 Shared Memory & Blackboard",
                "6. ✅ Verification & Safety Checks",
                "7. 📦 Final Response Payload"
            ])

            # TAB 1: Orchestration
            with tab_orch:
                st.markdown("#### Multi-Agent State Machine Driven by Open-Source LLM")
                st.graphviz_chart("""
                digraph HospitalNavPipeline {
                    rankdir=LR;
                    node [shape=box, style="filled,rounded", fontname="Arial", color="#0284C7", fillcolor="#EFF6FF"];
                    edge [fontname="Arial", fontsize=10];

                    User [label="Patient Complaint", fillcolor="#F1F5F9", color="#64748B"];
                    A1 [label="Agent 1: User Request\n(LLM Triage & Intent)", fillcolor="#DBEAFE"];
                    A2 [label="Agent 2: Dept Finder\n(TF-IDF RAG Vector Search)", fillcolor="#E0E7FF"];
                    A3 [label="Agent 3: Navigation\n(Spatial Graph & Step-Free)", fillcolor="#FEF3C7"];
                    A4 [label="Agent 4: Final Assistant\n(LLM Synthesis & Safety)", fillcolor="#D1FAE5"];
                    UI [label="Streamlit UI Card\n& Route Pass", fillcolor="#F8FAFC", color="#0284C7"];

                    User -> A1 [label="Raw Query"];
                    A1 -> A2 [label="Triage & Symptoms"];
                    A2 -> A3 [label="Dept ID & Metadata"];
                    A3 -> A4 [label="Waypoints Graph"];
                    A4 -> UI [label="Validated Payload"];
                }
                """)

                st.markdown("##### Agent Execution Logs:")
                bb_data = current_res.get("blackboard_data", {})
                for key in ["agent1_output", "agent2_output", "agent3_output", "agent4_output"]:
                    a_data = bb_data.get(key, {})
                    if a_data:
                        st.info(f"**{a_data.get('agent_id')}**: {a_data.get('reasoning')}")

            # TAB 2: A2A Messages
            with tab_a2a:
                st.markdown("#### Agent-to-Agent (A2A) Message Transcripts")
                a2a_msgs = current_res.get("a2a_messages", [])
                for i, msg in enumerate(a2a_msgs, 1):
                    with st.expander(f"✉️ Message #{i}: {msg.sender} ➔ {msg.recipient} [{msg.action_intent}]"):
                        st.caption(f"Timestamp: {msg.timestamp}")
                        st.json(msg.payload)

            # TAB 3: RAG / Vector DB
            with tab_rag:
                st.markdown("#### Scikit-Learn RAG Engine Metadata & Vector Retrieval")
                idx_meta = rag_engine.get_vector_index_metadata()

                col_m1, col_m2, col_m3 = st.columns(3)
                col_m1.metric("Indexed Documents", idx_meta["total_documents_indexed"])
                col_m2.metric("Vocabulary Tokens", idx_meta["vocabulary_size"])
                col_m3.metric("Vector Matrix Shape", idx_meta["vector_matrix_shape"])

                st.code(idx_meta["search_algorithm"])

                st.markdown("##### Retrieved Document Chunks & Similarity Scores:")
                a2 = current_res.get("blackboard_data", {}).get("agent2_output", {})
                st.json(a2.get("retrieved_chunks", []))

                st.markdown("##### Spatial Floor-Plan Graph Retrieved (`hospital_maps.json`):")
                spatial_graph = current_res.get("blackboard_data", {}).get("spatial_route_graph", {})
                if spatial_graph:
                    st.json(spatial_graph)

            # TAB 4: Tools Execution & LLM Inference Logs
            with tab_tools:
                st.markdown("#### Open-Source LLM Inference & Tool Audit Logs")
                st.caption(f"Active Open-Source LLM Engine: {llm_meta.get('provider', llm_provider)} ({llm_meta.get('model_name', 'google/flan-t5-small')})")

                llm_logs = current_res.get("llm_logs", [])
                if llm_logs:
                    for idx, l in enumerate(llm_logs, 1):
                        with st.expander(f"🤖 LLM Inference #{idx}: {l.invoking_agent} [{l.provider}] — {l.latency_ms}ms"):
                            st.write(f"**Model Name:** `{l.model_name}` | **Prompt Tokens:** `{l.prompt_tokens}`")
                            st.write("**Prompt Sent to LLM:**")
                            st.code(l.prompt_text)
                            st.write("**Generated LLM Output:**")
                            st.success(l.generated_text)

                st.markdown("##### Tool Invocation Audit Dataframe:")
                tool_logs = current_res.get("tool_logs", [])
                if tool_logs:
                    t_df = pd.DataFrame([
                        {
                            "Timestamp": t.timestamp,
                            "Tool Name": t.tool_name,
                            "Invoking Agent": t.invoking_agent,
                            "Input Arguments": json.dumps(t.input_args),
                            "Output Result": json.dumps(t.output_result)
                        }
                        for t in tool_logs
                    ])
                    st.dataframe(t_df, use_container_width=True)

            # TAB 5: Shared Memory & Blackboard
            with tab_mem:
                st.markdown("#### Shared Agent Blackboard Memory Context")
                st.json(current_res.get("blackboard_data", {}))

            # TAB 6: Verification & Safety Checks
            with tab_verif:
                st.markdown("#### System Safety & Verification Checks Dataframe")
                verif_checks = current_res.get("verification_checks", [])
                if verif_checks:
                    v_df = pd.DataFrame([
                        {
                            "Check Name": v.check_name,
                            "Status": v.status,
                            "Confidence": f"{v.confidence_score:.2f}",
                            "Verification Details": v.details
                        }
                        for v in verif_checks
                    ])
                    st.dataframe(v_df, use_container_width=True)

            # TAB 7: Final Response Payload
            with tab_raw:
                st.markdown("#### Raw Emitted JSON Payload with Open-Source LLM Metadata")
                st.json(payload)


def main():
    st.set_page_config(
        page_title="Apex SmartHealth - AI Hospital Assistant",
        page_icon="🏥",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    rag_engine, memory, llm_engine = get_rag_and_memory()
    llm_provider = DEFAULT_LLM_PROVIDER

    # Initialize Session State Variables
    if "app_mode" not in st.session_state:
        st.session_state["app_mode"] = MODE_NAVIGATION

    if "active_view" not in st.session_state:
        st.session_state["active_view"] = "patient"

    if "current_result" not in st.session_state:
        st.session_state["current_result"] = None

    if "query_input" not in st.session_state:
        st.session_state["query_input"] = "Grandfather having acute chest pain and shortness of breath"

    if "nav_wheelchair_state" not in st.session_state:
        st.session_state["nav_wheelchair_state"] = False

    if "wheelchair_route_toggle" not in st.session_state:
        st.session_state["wheelchair_route_toggle"] = st.session_state["nav_wheelchair_state"]

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    if "diagno_bookings" not in st.session_state:
        st.session_state["diagno_bookings"] = []

    if "selected_diagno_service" not in st.session_state:
        st.session_state["selected_diagno_service"] = None

    # Process cross-module handoff BEFORE any navigation widgets instantiate
    pending_handoff = st.session_state.pop("pending_nav_handoff", None)
    if pending_handoff:
        st.session_state["app_mode"] = MODE_NAVIGATION
        st.session_state["query_input"] = pending_handoff["query"]
        st.session_state["main_query_text"] = pending_handoff["query"]
        st.session_state["nav_wheelchair_state"] = bool(pending_handoff.get("wheelchair_mode", False))
        st.session_state["wheelchair_route_toggle"] = bool(pending_handoff.get("wheelchair_mode", False))
        st.session_state["auto_run"] = True
        st.session_state["active_view"] = "patient"
        st.session_state["active_handoff_banner"] = pending_handoff

    # Inject Formal Light Medical Theme CSS
    st.markdown("""
    <style>
        /* Base Page Styling */
        .stApp {
            background-color: #FFFFFF;
            color: #0F172A;
        }

        /* Centered Top Header Bar */
        .header-bar {
            background: linear-gradient(135deg, #0F172A 0%, #1E293B 45%, #0284C7 100%);
            padding: 1.5rem 2rem;
            border-radius: 14px;
            color: #FFFFFF;
            box-shadow: 0 8px 20px rgba(15, 23, 42, 0.14);
            margin-bottom: 1.15rem;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            text-align: center;
            gap: 0.45rem;
            width: 100%;
        }
        .header-title {
            font-size: 1.95rem;
            font-weight: 800;
            color: #FFFFFF;
            letter-spacing: -0.5px;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 12px;
        }
        .header-subtitle {
            font-size: 0.96rem;
            color: #E2E8F0;
            font-weight: 500;
        }
        .header-status {
            background: rgba(235, 243, 250, 0.16);
            border: 1px solid #BFD7EA;
            color: #EBF3FA;
            padding: 0.3rem 0.9rem;
            border-radius: 999px;
            font-size: 0.84rem;
            font-weight: 600;
            margin-top: 0.15rem;
        }

        /* Centered Prominent Top Mode Pill Tabs */
        .st-key-mode_nav_bar {
            display: flex;
            justify-content: center;
            width: 100%;
            margin-bottom: 1.3rem;
        }
        .st-key-mode_nav_bar > div[data-testid="stHorizontalBlock"] {
            width: 100%;
            display: flex;
            justify-content: center;
            align-items: center;
        }
        .st-key-mode_nav_bar button {
            border-radius: 999px !important;
            padding: 0.72rem 1.45rem !important;
            min-height: 3.15rem !important;
            transition: all 0.18s ease-in-out !important;
        }
        .st-key-mode_nav_bar button p,
        .st-key-mode_nav_bar button span {
            font-size: 1.12rem !important;
            font-weight: 700 !important;
        }
        .st-key-mode_nav_bar button[kind="secondary"],
        .st-key-mode_nav_bar button[data-testid="stBaseButton-secondary"] {
            background-color: #EBF3FA !important;
            color: #0F172A !important;
            border: 1.5px solid #BFD7EA !important;
        }
        .st-key-mode_nav_bar button[kind="secondary"]:hover,
        .st-key-mode_nav_bar button[data-testid="stBaseButton-secondary"]:hover {
            background-color: #D6EAF8 !important;
            border-color: #0284C7 !important;
        }
        .st-key-mode_nav_bar button[kind="primary"],
        .st-key-mode_nav_bar button[data-testid="stBaseButton-primary"] {
            background-color: #0284C7 !important;
            color: #FFFFFF !important;
            border: 1.5px solid #0369A1 !important;
            box-shadow: 0 4px 12px rgba(2, 132, 199, 0.25) !important;
        }

        /* Crisp White Text Area & Inputs */
        .stTextArea textarea,
        .stTextInput input,
        .stNumberInput input,
        .stDateInput input {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border: 1px solid #BFD7EA !important;
            border-radius: 8px !important;
            font-size: 0.98rem !important;
        }
        div[data-baseweb="select"] > div {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border: 1px solid #BFD7EA !important;
            border-radius: 8px !important;
        }
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] input {
            color: #0F172A !important;
        }
        div[data-testid="stRadio"] label,
        div[data-testid="stCheckbox"] label {
            color: #0F172A !important;
        }

        /* Sidebar Styling */
        section[data-testid="stSidebar"] {
            background-color: #F8FBFE !important;
            border-right: 1px solid #BFD7EA;
        }

        /* Cards & Containers */
        .med-card {
            background: #FFFFFF;
            border-radius: 12px;
            padding: 1.35rem;
            border: 1px solid #BFD7EA;
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
            margin-bottom: 1.15rem;
        }

        .triage-banner {
            padding: 0.95rem 1.25rem;
            border-radius: 10px;
            font-weight: 700;
            font-size: 1.05rem;
            margin-bottom: 1.15rem;
            border-left: 6px solid;
        }

        .hotline-banner {
            background: #FEF2F2;
            border: 1px solid #FCA5A5;
            padding: 0.85rem;
            border-radius: 10px;
            color: #991B1B;
            font-size: 0.9rem;
            margin-bottom: 1.1rem;
        }

        /* Ensure 7 Engineering Tab Headers Stay Crisp & Visible in Light Theme */
        button[data-baseweb="tab"] {
            color: #0F172A !important;
            background-color: #EBF3FA !important;
            border-radius: 8px 8px 0 0 !important;
            padding: 0.55rem 0.9rem !important;
            font-weight: 600 !important;
            border: 1px solid #BFD7EA !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            background-color: #D6EAF8 !important;
            color: #0F172A !important;
            border-bottom: 3px solid #0284C7 !important;
        }
    </style>
    """, unsafe_allow_html=True)

    # --------------------------------------------------------------------------
    # SIDEBAR: Hotline, Actions, Presets, Pre-Visit Tips, History & Directory
    # --------------------------------------------------------------------------
    with st.sidebar:
        st.markdown("### 🏥 Apex SmartHealth")
        st.caption("Main Campus — Building A, B & C")

        st.markdown("""
        <div class='hotline-banner'>
            🚨 <b>24/7 Emergency &amp; Trauma</b><br/>
            Priority Hotline: <b style='color:#DC2626; font-size:1.1rem;'>108</b> / +1-800-APEX-SMART
        </div>
        """, unsafe_allow_html=True)

        if st.button("➕ New Patient Inquiry", use_container_width=True, type="secondary"):
            st.session_state["query_input"] = ""
            st.session_state["main_query_text"] = ""
            st.session_state["nav_wheelchair_state"] = False
            st.session_state["wheelchair_route_toggle"] = False
            st.session_state["current_result"] = None
            st.session_state["active_view"] = "patient"
            st.session_state["app_mode"] = MODE_NAVIGATION
            st.session_state.pop("active_handoff_banner", None)
            st.rerun()

        st.markdown("---")

        # Dynamic Pre-Visit Preparation Tips relocated to Sidebar
        active_res = st.session_state.get("current_result")
        with st.expander("📋 Pre-Visit Preparation Tips", expanded=(active_res is not None)):
            if active_res is not None:
                active_payload = active_res.get("payload", {})
                active_dept = active_payload.get("department_location", {}).get("name", "Selected Department")
                st.caption(f"Tailored for: **{active_dept}**")
                for tip in active_payload.get("pre_visit_tips", GENERAL_PRE_VISIT_TIPS):
                    st.markdown(f"- {tip}")
            else:
                st.caption("General Hospital Visit Checklist:")
                for tip in GENERAL_PRE_VISIT_TIPS:
                    st.markdown(f"- {tip}")

        st.markdown("---")

        st.markdown("### ⚡ Interactive Presets")
        st.caption("Click a scenario to auto-run the pipeline:")

        presets = [
            ("🚨 Severe Chest Pressure", "Grandfather having acute chest pain and shortness of breath"),
            ("🦵 Twisted Ankle & Swelling", "Need knee X-ray after falling from stairs, joint swelling"),
            ("🧠 Brain MRI Scan", "Brain scan / MRI appointment for chronic migraine and numbness"),
            ("👶 Pediatric Vaccine", "Pediatric vaccination checkup for 2-year old toddler"),
            ("🩸 Routine Blood Test", "Where do I give fasting blood sample for thyroid test?"),
            ("👁️ Blurry Vision Check", "Blurry vision in left eye and severe eye strain")
        ]

        for emoji_label, q_text in presets:
            if st.button(emoji_label, key=f"p_{emoji_label}", use_container_width=True):
                st.session_state["query_input"] = q_text
                st.session_state["main_query_text"] = q_text
                st.session_state["auto_run"] = True
                st.session_state["app_mode"] = MODE_NAVIGATION
                st.session_state.pop("active_handoff_banner", None)
                st.rerun()

        st.markdown("---")

        st.markdown("### 📜 Consultation History")
        history_list = memory.chat_history or st.session_state["chat_history"]

        if history_list:
            for idx, h_item in enumerate(history_list[:6]):
                h_query = h_item.get("query", "Inquiry")
                h_time = h_item.get("timestamp", "")

                btn_label = f"⏱️ {h_time} | {h_query[:24]}..."
                if st.button(btn_label, key=f"hist_{idx}", use_container_width=True):
                    st.session_state["query_input"] = h_query
                    st.session_state["main_query_text"] = h_query
                    st.session_state["current_result"] = {
                        "payload": h_item["payload"],
                        "blackboard_data": h_item.get("blackboard_data", {}),
                        "a2a_messages": h_item.get("a2a_messages", []),
                        "tool_logs": h_item.get("tool_logs", []),
                        "llm_logs": h_item.get("llm_logs", []),
                        "verification_checks": h_item.get("verification_checks", [])
                    }
                    st.session_state["active_view"] = "patient"
                    st.session_state["app_mode"] = MODE_NAVIGATION
                    st.rerun()
        else:
            st.caption("No previous inquiries recorded in this session.")

        st.markdown("---")
        with st.expander("📚 Hospital Department Directory", expanded=False):
            for dept in rag_engine.departments:
                st.markdown(f"**{dept['name']}**")
                st.caption(f"📍 {dept['building']}, {dept['floor']} ({dept['wing']})")
                st.markdown("---")

    # --------------------------------------------------------------------------
    # CENTERED MAIN HEADER
    # --------------------------------------------------------------------------
    st.markdown("""
    <div class='header-bar'>
        <div class='header-title'>
            <svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
                <path d="M12 8v8"/>
                <path d="M8 12h8"/>
            </svg>
            Apex SmartHealth Hospital
        </div>
        <div class='header-subtitle'>
            Intelligent Clinical Wayfinding &amp; Diagnostic Service Platform
        </div>
        <div class='header-status'>
            ● Multi-Agent RAG &amp; Open-Source Clinical Guidance Online
        </div>
    </div>
    """, unsafe_allow_html=True)

    # --------------------------------------------------------------------------
    # CENTERED PROMINENT TOP-LEVEL MODE SELECTOR
    # --------------------------------------------------------------------------
    with st.container(key="mode_nav_bar"):
        _, m_col1, m_col2, _ = st.columns([1.1, 2.9, 2.9, 1.1], gap="medium")
        with m_col1:
            if st.button(
                MODE_NAVIGATION,
                key="mode_btn_nav",
                type="primary" if st.session_state["app_mode"] == MODE_NAVIGATION else "secondary",
                use_container_width=True,
            ):
                st.session_state["app_mode"] = MODE_NAVIGATION
                st.rerun()
        with m_col2:
            if st.button(
                MODE_DIAGNOCARE,
                key="mode_btn_diagno",
                type="primary" if st.session_state["app_mode"] == MODE_DIAGNOCARE else "secondary",
                use_container_width=True,
            ):
                st.session_state["app_mode"] = MODE_DIAGNOCARE
                st.rerun()

    if st.session_state["app_mode"] == MODE_NAVIGATION:
        _render_navigation_module(rag_engine, memory, llm_engine, llm_provider)
    else:
        render_diagnocare_module(llm_engine, llm_provider)


if __name__ == "__main__":
    main()
