"""
DiagnoCare: Diagnostics & Service Booking Module for Apex SmartHealth Hospital.
Progressive 3-step clinical booking experience:
  Step 1: Powder Blue Diagnostic Services Catalog & Department Mapping Cards
  Step 2: Progressive Disclosure Patient Details & History Booking Form
  Step 3: Clean Structured Confirmation Summary + Booking Slip + Navigation Handoff
"""

from datetime import date, datetime
import json
import os
import random
from typing import Any, Dict, List
import streamlit as st

from llm_engine import OpenSourceLLMEngine


DEFAULT_CATALOG_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "documents",
    "diagnostic_services.json",
)


@st.cache_data
def load_diagnostic_catalog(catalog_path: str = DEFAULT_CATALOG_PATH) -> Dict[str, Any]:
    """Loads diagnostic tests, time slots, and returning patient records from JSON."""
    with open(catalog_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _generate_unique_token(existing_bookings: List[Dict[str, Any]]) -> str:
    """Generates a unique DC-YYYY-XXX booking token ID."""
    existing_tokens = {b.get("token_id") for b in existing_bookings}
    year_str = datetime.now().strftime("%Y")
    for _ in range(50):
        candidate = f"DC-{year_str}-{random.randint(100, 999)}"
        if candidate not in existing_tokens:
            return candidate
    return f"DC-{year_str}-{len(existing_bookings) + 100}"


def _build_tailored_checklist(
    selected_tests: List[Dict[str, Any]],
    patient_info: Dict[str, Any],
    wheelchair_assistance: bool,
) -> List[str]:
    """Builds deterministic clinical prep items tailored to booked tests and patient history."""
    checklist: List[str] = []
    prep_texts = " | ".join(t.get("prep", "") for t in selected_tests).lower()
    test_names = " | ".join(t.get("name", "") for t in selected_tests).lower()
    history_text = (patient_info.get("history") or "").lower()

    if "8 hours" in prep_texts or "morning fasting" in prep_texts:
        checklist.append(
            "🍽️ Fast for 8–10 hours before sample collection (plain water is permitted; avoid tea, coffee, or juice)."
        )
    elif "4-hr fasting" in prep_texts:
        checklist.append(
            "🍽️ Avoid solid food for 4 hours prior to your 3T MRI scan; stay lightly hydrated with plain water."
        )

    if "metal" in prep_texts or "mri" in test_names or "x-ray" in test_names:
        checklist.append(
            "🧲 Remove jewelry, watches, belts, and metallic accessories; inform MRI staff of any implants or pacemakers."
        )

    if "dilated" in prep_texts or "retinal" in test_names:
        checklist.append(
            "🕶️ Bring sunglasses and arrange transport home, as pupil-dilating drops cause temporary glare and near blur."
        )

    if "ecg" in test_names or "echocardiogram" in test_names:
        checklist.append(
            "🫀 Wear a comfortable two-piece outfit and avoid chest lotions or oils before ECG/Echo lead placement."
        )

    if "diabetes" in history_text or "diabetic" in test_names:
        checklist.append(
            "💊 Carry regular diabetes medication and a light snack to consume right after your fasting blood draw."
        )

    if "hypertension" in history_text:
        checklist.append(
            "🩺 Continue prescribed blood pressure tablets with a small sip of water unless advised otherwise."
        )

    if "asthma" in history_text:
        checklist.append(
            "🌬️ Keep your rescue inhaler handy and notify the technologist if you feel short of breath while lying flat."
        )

    if wheelchair_assistance:
        checklist.append(
            "♿ Accessibility Desk alerted for step-free wheelchair/porter escort upon arrival at Main Entrance A."
        )

    checklist.append(
        "🪪 Arrive 15 minutes early with valid photo ID, your DiagnoCare Booking ID, and prior clinical reports."
    )
    return checklist


def generate_ai_preparation_advisory(
    llm_engine: OpenSourceLLMEngine,
    llm_provider: str,
    selected_tests: List[Dict[str, Any]],
    patient_info: Dict[str, Any],
    wheelchair_assistance: bool,
) -> Dict[str, Any]:
    """
    Calls OpenSourceLLMEngine to synthesize a reassuring Pre-Test Preparation Advisory
    and pairs it with structured test- and history-specific checklist items.
    """
    test_summary = "; ".join(
        f"{t['name']} (Dept: {t['department']}, Prep: {t['prep']})" for t in selected_tests
    )
    history_str = patient_info.get("history") or "No prior chronic conditions reported"

    prompt = (
        f"Generate a short, reassuring pre-test preparation advisory for patient "
        f"{patient_info.get('name', 'Patient')} (Age {patient_info.get('age', 'N/A')}). "
        f"Medical history: {history_str}. "
        f"Booked diagnostic tests: {test_summary}. "
        f"Wheelchair/porter assistance requested: {'Yes' if wheelchair_assistance else 'No'}."
    )

    llm_resp = llm_engine.generate(prompt=prompt, task="advisory", provider=llm_provider)
    checklist = _build_tailored_checklist(selected_tests, patient_info, wheelchair_assistance)

    raw_text = (llm_resp.get("generated_text") or "").strip()
    is_generic_fallback = (
        llm_resp.get("fallback_used", False)
        or "Local Open-Source LLM Reasoning Completed" in raw_text
        or len(raw_text) < 25
    )

    if is_generic_fallback:
        depts = sorted({t["department"] for t in selected_tests})
        advisory_summary = (
            f"Prepared for {patient_info.get('name', 'Patient')} at {', '.join(depts)}."
        )
    else:
        advisory_summary = raw_text

    return {
        "summary": advisory_summary,
        "checklist": checklist,
        "llm_metadata": {
            "provider": llm_resp.get("provider", llm_provider),
            "model_name": llm_resp.get("model_name", "google/flan-t5-small"),
            "latency_ms": llm_resp.get("latency_ms", 0),
            "fallback_used": llm_resp.get("fallback_used", False),
        },
    }


def generate_booking_slip_text(booking: Dict[str, Any]) -> str:
    """Formats a downloadable plain-text Diagnostic Booking Slip."""
    patient = booking.get("patient", {})
    advisory = booking.get("advisory", {})
    llm_meta = advisory.get("llm_metadata", {})

    lines = [
        "============================================================",
        "             APEX SMARTHEALTH HOSPITAL                      ",
        "             DIAGNOCARE DIAGNOSTIC BOOKING SLIP             ",
        "============================================================",
        f"Booking Token ID : {booking.get('token_id')}",
        f"Status           : {booking.get('status', 'Confirmed')}",
        f"Booked At        : {booking.get('created_at')}",
        "------------------------------------------------------------",
        "PATIENT DETAILS:",
        f"Patient Type     : {patient.get('patient_type')}",
        f"Patient ID       : {patient.get('patient_id')}",
        f"Full Name        : {patient.get('name')}",
        f"Age              : {patient.get('age')}",
        f"Phone / Contact  : {patient.get('phone')}",
        f"Medical History  : {patient.get('history') or 'None reported'}",
        "------------------------------------------------------------",
        "APPOINTMENT SCHEDULE:",
        f"Preferred Date   : {booking.get('preferred_date')}",
        f"Time Slot        : {booking.get('time_slot')}",
        f"Mobility Assist  : {'Yes (Wheelchair / Porter Requested)' if booking.get('wheelchair_assistance') else 'Standard Arrival'}",
        f"Total Duration   : {booking.get('total_duration_mins')} mins",
        f"Estimated Cost   : INR {booking.get('total_cost_inr'):,}",
        "------------------------------------------------------------",
        "BOOKED DIAGNOSTIC TESTS & LOCATIONS:",
    ]

    for idx, test in enumerate(booking.get("tests", []), 1):
        lines.extend([
            f"  {idx}. {test['name']} [{test['test_id']}]",
            f"     Department : {test['department']}",
            f"     Location   : {test['location']}",
            f"     Prep       : {test['prep']} | Cost: {test['cost_display']} | Duration: {test['duration_display']}",
        ])

    lines.extend([
        "------------------------------------------------------------",
        f"PRE-TEST PREPARATION CHECKLIST ({llm_meta.get('model_name', 'Open-Source LLM')}):",
    ])
    for item in advisory.get("checklist", []):
        lines.append(f"  * {item}")

    lines.extend([
        "============================================================",
        "  Present this slip at the Diagnostic Reception / Kiosk.    ",
        "============================================================",
    ])
    return "\n".join(lines)


def _render_step1_catalog_grid(tests: List[Dict[str, Any]]) -> None:
    """Step 1: Renders formal Powder Blue diagnostic service cards in a 3-column grid."""
    st.markdown("#### Step 1 · Select a Diagnostic Service")
    st.caption("Choose a diagnostic test or screening below to open your appointment booking form.")

    selected_id = st.session_state.get("selected_diagno_service")

    for row_start in range(0, len(tests), 3):
        row_tests = tests[row_start:row_start + 3]
        cols = st.columns(3, gap="medium")
        for col, test in zip(cols, row_tests):
            is_selected = selected_id == test["test_id"]
            border_style = "2px solid #0284C7" if is_selected else "1px solid #BFD7EA"
            bg_color = "#D6EAF8" if is_selected else "#EBF3FA"
            badge_html = (
                "<span style='background:#0284C7; color:#FFFFFF; padding:0.15rem 0.55rem; "
                "border-radius:999px; font-size:0.75rem; font-weight:700;'>Selected</span>"
                if is_selected
                else f"<span style='background:#FFFFFF; color:#0F172A; border:1px solid #BFD7EA; "
                f"padding:0.15rem 0.55rem; border-radius:999px; font-size:0.75rem; font-weight:600;'>"
                f"{test['category']}</span>"
            )

            with col:
                st.markdown(
                    f"""
                    <div style='background:{bg_color}; border:{border_style}; border-radius:12px;
                                padding:1.05rem 1.1rem; color:#0F172A; min-height:225px;
                                display:flex; flex-direction:column; justify-content:space-between;
                                margin-bottom:0.5rem; box-shadow:0 2px 8px rgba(15,23,42,0.04);'>
                        <div>
                            <div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:0.5rem; gap:6px;'>
                                <span style='font-size:0.78rem; font-weight:700; color:#334155;'>{test['test_id']}</span>
                                {badge_html}
                            </div>
                            <div style='font-size:1.04rem; font-weight:700; color:#0F172A; line-height:1.3; margin-bottom:0.55rem;'>
                                {test['name']}
                            </div>
                            <div style='font-size:0.86rem; color:#0F172A; margin-bottom:0.3rem;'>
                                <b>Dept:</b> {test['department']}
                            </div>
                            <div style='font-size:0.84rem; color:#334155; margin-bottom:0.45rem;'>
                                📍 {test['location']}
                            </div>
                            <div style='font-size:0.84rem; color:#0F172A; background:#FFFFFF; border:1px solid #BFD7EA;
                                        border-radius:8px; padding:0.4rem 0.6rem; margin-bottom:0.55rem;'>
                                <b>Prep:</b> {test['prep']}
                            </div>
                        </div>
                        <div style='display:flex; justify-content:space-between; align-items:center;
                                    border-top:1px solid #BFD7EA; padding-top:0.5rem; font-size:0.9rem;'>
                            <span style='font-weight:800; color:#0F172A;'>{test['cost_display']}</span>
                            <span style='color:#334155; font-weight:600;'>⏱️ {test['duration_display']}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if st.button(
                    "Select This Service",
                    key=f"dc_select_card_{test['test_id']}",
                    type="primary" if is_selected else "secondary",
                    use_container_width=True,
                ):
                    st.session_state["selected_diagno_service"] = test["test_id"]
                    st.rerun()


def _render_patient_intake_section(returning_patients: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Renders New vs Returning Patient selection and returns structured patient info."""
    st.markdown("##### Patient Details & History")
    patient_type = st.radio(
        "Select Patient Type:",
        options=["New Patient", "Returning Patient"],
        horizontal=True,
        key="dc_patient_type",
    )

    if patient_type == "Returning Patient":
        patient_map = {
            f"{p['patient_id']} — {p['name']} (Age {p['age']})": p
            for p in returning_patients
        }
        selected_label = st.selectbox(
            "Select Returning Patient Record:",
            options=list(patient_map.keys()),
            key="dc_returning_patient_select",
        )
        p_rec = patient_map[selected_label]

        past_tests_html = "".join(
            f"<li style='margin-bottom:0.2rem;'><b>{pt['test']}</b> ({pt['date']}) — "
            f"<span style='color:#334155;'>{pt['result_note']}</span></li>"
            for pt in p_rec.get("past_tests", [])
        )
        st.markdown(
            f"""
            <div style='background:#EBF3FA; border:1px solid #BFD7EA; border-radius:10px;
                        padding:0.9rem 1.1rem; margin-bottom:0.9rem; color:#0F172A;'>
                <div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; margin-bottom:0.35rem;'>
                    <span style='font-size:1rem; font-weight:700;'>
                        🪪 {p_rec['name']} ({p_rec['patient_id']})
                    </span>
                    <span style='background:#FFFFFF; color:#0F172A; border:1px solid #BFD7EA;
                                 padding:0.15rem 0.6rem; border-radius:999px; font-size:0.78rem; font-weight:700;'>
                        Verified Returning Patient
                    </span>
                </div>
                <div style='font-size:0.88rem; margin-bottom:0.25rem;'>
                    <b>Age:</b> {p_rec['age']} yrs &nbsp;|&nbsp; <b>Phone:</b> {p_rec['phone']} &nbsp;|&nbsp;
                    <b>History:</b> {p_rec['history']}
                </div>
                <div style='font-size:0.86rem;'>
                    <b>Past Diagnostic Tests:</b>
                    <ul style='margin:0.2rem 0 0 1.1rem; padding:0;'>{past_tests_html}</ul>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return {
            "patient_type": "Returning Patient",
            "patient_id": p_rec["patient_id"],
            "name": p_rec["name"],
            "age": p_rec["age"],
            "phone": p_rec["phone"],
            "history": p_rec["history"],
            "past_tests": p_rec.get("past_tests", []),
        }

    c1, c2, c3 = st.columns([2, 1, 2])
    with c1:
        new_name = st.text_input(
            "Patient Full Name *",
            placeholder="e.g., Priya Nair",
            key="dc_new_name",
        )
    with c2:
        new_age = st.number_input(
            "Age *",
            min_value=1,
            max_value=120,
            value=35,
            step=1,
            key="dc_new_age",
        )
    with c3:
        new_phone = st.text_input(
            "Phone / Registration ID *",
            placeholder="e.g., +91-98111-45012",
            key="dc_new_phone",
        )

    new_history = st.text_input(
        "Relevant Medical Conditions / Allergies (Optional)",
        placeholder="e.g., Mild asthma, penicillin allergy, or cardiac implant",
        key="dc_new_history",
    )
    return {
        "patient_type": "New Patient",
        "patient_id": "NEW-WALKIN",
        "name": new_name.strip(),
        "age": int(new_age),
        "phone": new_phone.strip(),
        "history": new_history.strip() or "None reported",
        "past_tests": [],
    }


def _render_step2_booking_form(
    selected_test: Dict[str, Any],
    all_tests: List[Dict[str, Any]],
    returning_patients: List[Dict[str, Any]],
    time_slots: List[str],
    llm_engine: OpenSourceLLMEngine,
    llm_provider: str,
) -> None:
    """Step 2: Progressive disclosure booking form displayed only once a service is selected."""
    st.markdown("---")
    hdr_col, clr_col = st.columns([4, 1.3])
    with hdr_col:
        st.markdown("#### Step 2 · Patient Details & Appointment Booking")
    with clr_col:
        if st.button("✕ Change / Clear Service", key="dc_clear_service_btn", type="secondary", use_container_width=True):
            st.session_state["selected_diagno_service"] = None
            st.rerun()

    st.markdown(
        f"""
        <div style='background:#EBF3FA; border:1px solid #BFD7EA; border-left:5px solid #0284C7;
                    border-radius:10px; padding:0.9rem 1.15rem; margin-bottom:1rem; color:#0F172A;'>
            <div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;'>
                <div>
                    <span style='font-size:0.8rem; font-weight:700; color:#0284C7; text-transform:uppercase;'>
                        Pre-Selected Diagnostic Service
                    </span>
                    <div style='font-size:1.1rem; font-weight:800; color:#0F172A;'>
                        {selected_test['name']} ({selected_test['test_id']})
                    </div>
                    <div style='font-size:0.9rem; color:#334155;'>
                        🏥 {selected_test['department']} — {selected_test['location']} &nbsp;|&nbsp;
                        🧪 Prep: <b>{selected_test['prep']}</b>
                    </div>
                </div>
                <div style='text-align:right;'>
                    <div style='font-size:1.1rem; font-weight:800; color:#0F172A;'>{selected_test['cost_display']}</div>
                    <div style='font-size:0.85rem; color:#334155;'>⏱️ {selected_test['duration_display']}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tests_by_id = {t["test_id"]: t for t in all_tests}
    additional_ids = st.multiselect(
        "Optional: Add Additional Tests to This Visit",
        options=[t["test_id"] for t in all_tests if t["test_id"] != selected_test["test_id"]],
        format_func=lambda tid: f"{tid} | {tests_by_id[tid]['name']} — {tests_by_id[tid]['cost_display']}",
        key=f"dc_extra_tests_{selected_test['test_id']}",
    )
    selected_tests = [selected_test] + [tests_by_id[tid] for tid in additional_ids]

    patient_info = _render_patient_intake_section(returning_patients)

    st.markdown("##### Preferred Schedule & Arrival Assistance")
    col_d, col_t, col_w = st.columns([1.2, 1.4, 1.4])
    with col_d:
        preferred_date = st.date_input(
            "Preferred Appointment Date:",
            value=date.today(),
            min_value=date.today(),
            key="dc_pref_date",
        )
    with col_t:
        time_slot = st.selectbox(
            "Preferred Time Slot:",
            options=time_slots,
            key="dc_time_slot",
        )
    with col_w:
        st.write("")
        wheelchair_assistance = st.checkbox(
            "♿ Need Wheelchair / Porter Assistance at Arrival",
            value=False,
            key="dc_wheelchair_assist",
            help="Alerts the Accessibility Desk and carries over to step-free navigation.",
        )

    confirm_col, _ = st.columns([2, 3])
    with confirm_col:
        confirm_clicked = st.button(
            "✅ Confirm Diagnostic Booking",
            type="primary",
            use_container_width=True,
            key="dc_confirm_booking_btn",
        )

    if confirm_clicked:
        validation_errors: List[str] = []
        if not patient_info.get("name"):
            validation_errors.append("Please enter the patient's full name.")
        if not patient_info.get("phone"):
            validation_errors.append("Please enter a phone number or registration ID.")

        if validation_errors:
            for err in validation_errors:
                st.warning(err)
            return

        with st.spinner("🤖 Generating Tailored Pre-Test Preparation Checklist..."):
            advisory = generate_ai_preparation_advisory(
                llm_engine=llm_engine,
                llm_provider=llm_provider,
                selected_tests=selected_tests,
                patient_info=patient_info,
                wheelchair_assistance=wheelchair_assistance,
            )

        token_id = _generate_unique_token(st.session_state["diagno_bookings"])
        new_booking = {
            "token_id": token_id,
            "status": "Confirmed",
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "patient": patient_info,
            "tests": selected_tests,
            "preferred_date": preferred_date.strftime("%Y-%m-%d"),
            "time_slot": time_slot,
            "wheelchair_assistance": wheelchair_assistance,
            "total_cost_inr": sum(t["cost_inr"] for t in selected_tests),
            "total_duration_mins": sum(t["duration_mins"] for t in selected_tests),
            "advisory": advisory,
        }
        st.session_state["diagno_bookings"].insert(0, new_booking)
        st.session_state["selected_diagno_service"] = None
        st.rerun()


def _trigger_navigation_handoff(target_test: Dict[str, Any], booking: Dict[str, Any]) -> None:
    """Queues a clean cross-module handoff to Smart Hospital Navigation and reruns."""
    st.session_state["pending_nav_handoff"] = {
        "query": target_test["nav_query"],
        "wheelchair_mode": bool(booking.get("wheelchair_assistance", False)),
        "booking_token": booking.get("token_id"),
        "department": target_test.get("department"),
        "test_name": target_test.get("name"),
    }
    st.rerun()


def _render_step3_confirmation_summary(bookings: List[Dict[str, Any]]) -> None:
    """Step 3: Renders clean, structured 2-column confirmation summary cards."""
    if not bookings:
        return

    st.markdown("---")
    st.markdown("#### Step 3 · Confirmed Diagnostic Booking Summary")

    for idx, booking in enumerate(bookings):
        token_id = booking["token_id"]
        patient = booking["patient"]
        tests = booking["tests"]
        advisory = booking["advisory"]
        wheelchair = bool(booking.get("wheelchair_assistance", False))

        booked_test_str = ", ".join(f"{t['name']} ({t['cost_display']})" for t in tests)
        dept_floor_str = " | ".join(
            dict.fromkeys(f"{t['department']} — {t['location']}" for t in tests)
        )
        mobility_str = (
            "♿ Wheelchair / Porter Assistance Requested"
            if wheelchair
            else "🚶 Standard Arrival (No Porter Needed)"
        )
        checklist_html = "".join(
            f"<li style='margin-bottom:0.28rem;'>{item}</li>"
            for item in advisory.get("checklist", [])
        )

        st.markdown(
            f"""
            <div style='background:#FFFFFF; border:1px solid #BFD7EA; border-top:4px solid #0284C7;
                        border-radius:12px; padding:1.25rem 1.4rem; margin-bottom:0.85rem;
                        box-shadow:0 4px 12px rgba(15,23,42,0.05); color:#0F172A;'>
                <div style='display:flex; justify-content:space-between; align-items:center;
                            flex-wrap:wrap; gap:8px; padding-bottom:0.75rem; border-bottom:1px solid #EBF3FA;
                            margin-bottom:0.9rem;'>
                    <div style='font-size:1.15rem; font-weight:800; color:#0F172A;'>
                        ✅ Booking Confirmed
                    </div>
                    <span style='background:#EBF3FA; color:#0284C7; border:1px solid #BFD7EA;
                                 padding:0.2rem 0.75rem; border-radius:999px; font-size:0.85rem; font-weight:700;'>
                        Booking ID: {token_id}
                    </span>
                </div>
                <div style='display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:0.75rem 1.25rem;
                            margin-bottom:1rem;'>
                    <div style='background:#EBF3FA; border:1px solid #BFD7EA; border-radius:8px; padding:0.65rem 0.85rem;'>
                        <div style='font-size:0.76rem; font-weight:700; color:#334155; text-transform:uppercase;'>Booking ID</div>
                        <div style='font-size:0.96rem; font-weight:700; color:#0F172A;'>{token_id}</div>
                    </div>
                    <div style='background:#EBF3FA; border:1px solid #BFD7EA; border-radius:8px; padding:0.65rem 0.85rem;'>
                        <div style='font-size:0.76rem; font-weight:700; color:#334155; text-transform:uppercase;'>Patient Name &amp; ID</div>
                        <div style='font-size:0.96rem; font-weight:700; color:#0F172A;'>{patient['name']} ({patient['patient_id']} · Age {patient['age']})</div>
                    </div>
                    <div style='background:#EBF3FA; border:1px solid #BFD7EA; border-radius:8px; padding:0.65rem 0.85rem;'>
                        <div style='font-size:0.76rem; font-weight:700; color:#334155; text-transform:uppercase;'>Booked Test</div>
                        <div style='font-size:0.95rem; font-weight:600; color:#0F172A;'>{booked_test_str}</div>
                    </div>
                    <div style='background:#EBF3FA; border:1px solid #BFD7EA; border-radius:8px; padding:0.65rem 0.85rem;'>
                        <div style='font-size:0.76rem; font-weight:700; color:#334155; text-transform:uppercase;'>Mapped Department &amp; Floor</div>
                        <div style='font-size:0.95rem; font-weight:600; color:#0F172A;'>{dept_floor_str}</div>
                    </div>
                    <div style='background:#EBF3FA; border:1px solid #BFD7EA; border-radius:8px; padding:0.65rem 0.85rem;'>
                        <div style='font-size:0.76rem; font-weight:700; color:#334155; text-transform:uppercase;'>Time Slot</div>
                        <div style='font-size:0.95rem; font-weight:600; color:#0F172A;'>📅 {booking['preferred_date']} &nbsp;|&nbsp; ⏰ {booking['time_slot']}</div>
                    </div>
                    <div style='background:#EBF3FA; border:1px solid #BFD7EA; border-radius:8px; padding:0.65rem 0.85rem;'>
                        <div style='font-size:0.76rem; font-weight:700; color:#334155; text-transform:uppercase;'>Mobility Assistance</div>
                        <div style='font-size:0.95rem; font-weight:600; color:#0F172A;'>{mobility_str}</div>
                    </div>
                </div>
                <div style='background:#F8FAFC; border:1px solid #BFD7EA; border-radius:8px; padding:0.8rem 1rem;'>
                    <div style='font-size:0.86rem; font-weight:700; color:#0F172A; margin-bottom:0.35rem;'>
                        📋 Preparation Checklist
                    </div>
                    <ul style='margin:0 0 0 1.15rem; padding:0; font-size:0.9rem; color:#0F172A;'>
                        {checklist_html}
                    </ul>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        unique_dept_tests: Dict[str, Dict[str, Any]] = {}
        for t in tests:
            unique_dept_tests.setdefault(t["department"], t)

        target_test = tests[0]
        if len(unique_dept_tests) > 1:
            chosen_dept = st.selectbox(
                f"Select destination lab for {token_id} navigation:",
                options=list(unique_dept_tests.keys()),
                key=f"dc_nav_dept_{token_id}",
            )
            target_test = unique_dept_tests[chosen_dept]

        col_dl, col_nav = st.columns([1, 1], gap="medium")
        with col_dl:
            slip_text = generate_booking_slip_text(booking)
            st.download_button(
                label="📄 Download Booking Slip (.txt)",
                data=slip_text,
                file_name=f"diagnocare_slip_{token_id}.txt",
                mime="text/plain",
                key=f"dc_dl_{token_id}",
                use_container_width=True,
            )

        with col_nav:
            if st.button(
                "📍 Navigate to Diagnostic Lab Now ->",
                key=f"dc_nav_btn_{token_id}",
                type="primary",
                use_container_width=True,
            ):
                _trigger_navigation_handoff(target_test, booking)

        if idx < len(bookings) - 1:
            st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)


def render_diagnocare_module(llm_engine: OpenSourceLLMEngine, llm_provider: str) -> None:
    """Main entry point for the progressive 3-step DiagnoCare Booking Streamlit UI."""
    if "diagno_bookings" not in st.session_state:
        st.session_state["diagno_bookings"] = []

    if "selected_diagno_service" not in st.session_state:
        st.session_state["selected_diagno_service"] = None

    catalog = load_diagnostic_catalog()
    tests = catalog.get("diagnostic_tests", [])
    returning_patients = catalog.get("returning_patients", [])
    time_slots = catalog.get(
        "time_slots",
        [
            "09:00 AM - 10:00 AM",
            "11:00 AM - 12:00 PM",
            "02:30 PM - 03:30 PM",
            "04:30 PM - 05:30 PM",
        ],
    )

    # Step 1: Always shown at top of DiagnoCare
    _render_step1_catalog_grid(tests)

    # Step 2: Shown only after a service card is selected
    selected_id = st.session_state.get("selected_diagno_service")
    selected_test = next((t for t in tests if t["test_id"] == selected_id), None)
    if selected_test is not None:
        _render_step2_booking_form(
            selected_test=selected_test,
            all_tests=tests,
            returning_patients=returning_patients,
            time_slots=time_slots,
            llm_engine=llm_engine,
            llm_provider=llm_provider,
        )

    # Step 3: Clean structured confirmation cards for confirmed bookings
    _render_step3_confirmation_summary(st.session_state["diagno_bookings"])
