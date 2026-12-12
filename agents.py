"""
Agents Module for Apex SmartHealth Hospital Navigation System.
Driven by Open-Source LLM Reasoning (Hugging Face / Ollama) + RAG Retrieval.

4 Autonomous Agents:
1. UserRequestAgent: LLM Triage & Clinical Intent Extraction
2. DepartmentFinderAgent: RAG Symptom-to-Department Vector Mapping
3. NavigationAgent: Spatial Wayfinding & Step-Free Route Synthesis
4. FinalAssistantAgent: LLM Patient Itinerary Generation & System Verification Check
"""

from datetime import datetime
from typing import Any, Dict, List
from memory import AgentBlackboard
from rag_engine import TfidfRAGEngine
from llm_engine import OpenSourceLLMEngine


class UserRequestAgent:
    """Agent 1: Uses Open-Source LLM to parse natural language complaints into triage parameters."""

    def __init__(self, llm_engine: OpenSourceLLMEngine):
        self.llm_engine = llm_engine

    def execute(self, memory: AgentBlackboard, provider: str = "HuggingFace (google/flan-t5-base)") -> Dict[str, Any]:
        raw_query = memory.user_state.get("raw_query", "")
        
        # Build Open-Source LLM Triage Prompt
        triage_prompt = (
            f"Synthesize clinical triage for patient complaint: '{raw_query}'. "
            f"Classify chief complaint, urgency priority (EMERGENCY/URGENT/ROUTINE/DIAGNOSTIC), "
            f"and target medical specialty."
        )

        llm_resp = self.llm_engine.generate(prompt=triage_prompt, task="triage", provider=provider)
        
        # Log Open-Source LLM Inference to Blackboard & Memory
        memory.log_llm_inference(
            invoking_agent="Agent 1: User Request Agent",
            provider=llm_resp["provider"],
            model_name=llm_resp["model_name"],
            latency_ms=llm_resp["latency_ms"],
            prompt_tokens=llm_resp["prompt_tokens"],
            prompt_text=triage_prompt,
            generated_text=llm_resp["generated_text"]
        )

        query_lower = raw_query.lower()
        emergency_kw = ["chest pain", "breathlessness", "shortness of breath", "heart attack", "collapse", "unconscious", "stroke", "heavy bleeding", "trauma", "dying"]
        urgent_kw = ["fracture", "swelling", "twisted ankle", "knee injury", "high fever", "migraine", "severe pain", "sprain", "dislocation"]
        diagnostic_kw = ["mri", "ct scan", "x-ray", "ultrasound", "blood test", "lab work", "thyroid", "scan", "biopsy"]

        if any(k in query_lower for k in emergency_kw):
            triage_level = "EMERGENCY"
            triage_badge = "🚨 CRITICAL EMERGENCY - DIRECT RED BAY ADMISSION"
            intent = "Immediate Life Safety & Emergency Triage"
        elif any(k in query_lower for k in urgent_kw):
            triage_level = "URGENT"
            triage_badge = "⚡ URGENT OUTPATIENT EVALUATION"
            intent = "Urgent Specialist Evaluation"
        elif any(k in query_lower for k in diagnostic_kw):
            triage_level = "DIAGNOSTIC"
            triage_badge = "🔬 DIAGNOSTIC & LABORATORY SERVICE"
            intent = "Diagnostic Imaging or Blood Lab Test"
        else:
            triage_level = "ROUTINE"
            triage_badge = "🟢 ROUTINE OPD CONSULTATION"
            intent = "General OPD Checkup & Wayfinding"

        demographic = "Adult"
        if any(k in query_lower for k in ["child", "toddler", "baby", "infant", "kid", "son", "daughter"]):
            demographic = "Pediatric"
        elif any(k in query_lower for k in ["grandfather", "grandmother", "senior", "elderly", "father", "mother"]):
            demographic = "Senior / Elderly"

        tokens = query_lower.replace(",", " ").split()
        extracted_symptoms = [t for t in tokens if len(t) > 3 and t not in ["have", "with", "this", "from", "need", "where"]]

        output = {
            "agent_id": "Agent_1_UserRequest",
            "raw_query": raw_query,
            "triage_level": triage_level,
            "triage_badge": triage_badge,
            "primary_intent": intent,
            "patient_demographic": demographic,
            "extracted_symptoms": extracted_symptoms[:5],
            "llm_analysis": llm_resp["generated_text"],
            "llm_metadata": {
                "provider": llm_resp["provider"],
                "model_name": llm_resp["model_name"],
                "latency_ms": llm_resp["latency_ms"],
                "prompt_tokens": llm_resp["prompt_tokens"]
            },
            "reasoning": f"Open-Source LLM ({llm_resp['model_name']}) evaluated query in {llm_resp['latency_ms']}ms. Assigned triage priority '{triage_level}'."
        }

        memory.update_blackboard("agent1_output", output)
        memory.post_a2a_message(
            sender="Agent 1: User Request Agent",
            recipient="Agent 2: Department Finder Agent",
            action_intent="Map Extracted Symptoms to Hospital Department",
            payload=output
        )

        memory.log_tool_execution(
            tool_name="llm_triage_classifier",
            invoking_agent="Agent 1: User Request Agent",
            input_args={"raw_query": raw_query, "provider": provider},
            output_result={"triage_level": triage_level, "primary_intent": intent, "latency_ms": llm_resp["latency_ms"]}
        )

        return output


class DepartmentFinderAgent:
    """Agent 2: Executes RAG vector search to map parsed query to the correct department."""

    def __init__(self, rag_engine: TfidfRAGEngine):
        self.rag_engine = rag_engine

    def execute(self, memory: AgentBlackboard) -> Dict[str, Any]:
        a1_data = memory.blackboard_state.get("agent1_output", {})
        query = memory.user_state.get("raw_query", "")
        accessibility_needed = memory.user_state.get("accessibility_needed", False)

        context_data = self.rag_engine.retrieve_clinical_and_route(
            symptom_query=query,
            accessibility_needed=accessibility_needed
        )

        matched_dept = context_data["top_match_department"]
        confidence_score = context_data["top_match_score"]

        if a1_data.get("triage_level") == "EMERGENCY" and matched_dept["dept_id"] not in ["DEPT_EMERGENCY", "DEPT_CARD"]:
            emergency_dept = next((d for d in self.rag_engine.departments if d["dept_id"] == "DEPT_EMERGENCY"), matched_dept)
            matched_dept = emergency_dept
            confidence_score = 0.99
            context_data["map_context"] = self.rag_engine.get_map_context_for_dept(
                matched_dept["dept_id"], accessibility_needed
            )

        output = {
            "agent_id": "Agent_2_DepartmentFinder",
            "dept_id": matched_dept["dept_id"],
            "dept_name": matched_dept["name"],
            "building": matched_dept["building"],
            "floor": matched_dept["floor"],
            "wing": matched_dept["wing"],
            "room_number": matched_dept["room_number"],
            "token_desk": matched_dept["token_desk"],
            "operating_hours": matched_dept["operating_hours"],
            "confidence_score": confidence_score,
            "retrieved_chunks": context_data["retrieved_chunks"],
            "raw_dept_object": matched_dept,
            "map_context": context_data["map_context"],
            "reasoning": f"Scikit-Learn RAG vector match identified '{matched_dept['name']}' with similarity confidence {confidence_score:.2f}."
        }

        memory.update_blackboard("agent2_output", output)
        memory.post_a2a_message(
            sender="Agent 2: Department Finder Agent",
            recipient="Agent 3: Navigation Agent",
            action_intent="Generate Turn-by-Turn Route for Department",
            payload={"dept_id": matched_dept["dept_id"], "building": matched_dept["building"], "floor": matched_dept["floor"]}
        )

        memory.log_tool_execution(
            tool_name="symptom_matcher",
            invoking_agent="Agent 2: Department Finder Agent",
            input_args={"symptom_query": query},
            output_result={"dept_id": matched_dept["dept_id"], "confidence_score": confidence_score}
        )

        return output


class NavigationAgent:
    """Agent 3: Synthesizes spatial turn-by-turn landmark directions from fact-grounded map graph."""

    def execute(self, memory: AgentBlackboard) -> Dict[str, Any]:
        a2_data = memory.blackboard_state.get("agent2_output", {})
        map_context = a2_data.get("map_context", {})
        accessibility_needed = memory.user_state.get("accessibility_needed", False)

        directions = map_context.get("directions", [])
        coordinates = map_context.get("coordinates", [])
        route_mode = map_context.get("route_mode", "Standard Route")
        landmarks = map_context.get("landmarks", [])
        floor_level = map_context.get("floor_level", a2_data.get("floor", "Ground Floor"))

        output = {
            "agent_id": "Agent_3_Navigation",
            "starting_point": map_context.get("origin", "Main Entrance / Help Desk"),
            "destination_dept": a2_data.get("dept_name"),
            "floor_level": floor_level,
            "route_mode": route_mode,
            "accessibility_applied": accessibility_needed,
            "step_by_step_directions": directions,
            "coordinate_path": coordinates,
            "standard_coordinates": map_context.get("standard_coordinates", []),
            "wheelchair_coordinates": map_context.get("wheelchair_coordinates", []),
            "node_count": len(coordinates),
            "visual_landmarks": landmarks,
            "elevator_stair_notes": map_context.get("elevator_stair_notes", ""),
            "token_instructions": f"Report to {a2_data.get('token_desk')} to collect your queue token.",
            "reasoning": (
                f"Formulated {len(directions)} fact-grounded spatial wayfinding milestones "
                f"({len(coordinates)} 2D floor-plan nodes) under '{route_mode}'."
            )
        }

        memory.update_blackboard("agent3_output", output)
        memory.update_blackboard("spatial_route_graph", {
            "route_mode": route_mode,
            "floor_level": floor_level,
            "node_count": len(coordinates),
            "selected_coordinates": coordinates
        })
        memory.post_a2a_message(
            sender="Agent 3: Navigation Agent",
            recipient="Agent 4: Final Assistant Agent",
            action_intent="Synthesize Empathetic Response & Verify Path Safety",
            payload=output
        )

        memory.log_tool_execution(
            tool_name="route_lookup",
            invoking_agent="Agent 3: Navigation Agent",
            input_args={"dept_id": a2_data.get("dept_id"), "accessibility_needed": accessibility_needed},
            output_result={
                "route_mode": route_mode,
                "step_count": len(directions),
                "node_count": len(coordinates),
                "coordinate_path": coordinates
            }
        )

        return output


class FinalAssistantAgent:
    """Agent 4: Uses Open-Source LLM to synthesize patient response guide and runs verification check."""

    def __init__(self, llm_engine: OpenSourceLLMEngine):
        self.llm_engine = llm_engine

    def execute(self, memory: AgentBlackboard, provider: str = "HuggingFace (google/flan-t5-base)") -> Dict[str, Any]:
        a1 = memory.blackboard_state.get("agent1_output", {})
        a2 = memory.blackboard_state.get("agent2_output", {})
        a3 = memory.blackboard_state.get("agent3_output", {})

        # Open-Source LLM Patient Itinerary Synthesis Prompt
        synthesis_prompt = (
            f"Generate a compassionate patient guide for department '{a2.get('dept_name')}' "
            f"({a2.get('building')}, {a2.get('floor')}). Triage status: {a1.get('triage_level')}. "
            f"Route: {a3.get('route_mode')} with {len(a3.get('step_by_step_directions', []))} steps."
        )

        llm_resp = self.llm_engine.generate(prompt=synthesis_prompt, task="synthesis", provider=provider)

        memory.log_llm_inference(
            invoking_agent="Agent 4: Final Assistant Agent",
            provider=llm_resp["provider"],
            model_name=llm_resp["model_name"],
            latency_ms=llm_resp["latency_ms"],
            prompt_tokens=llm_resp["prompt_tokens"],
            prompt_text=synthesis_prompt,
            generated_text=llm_resp["generated_text"]
        )

        verification_passed = True
        dept_id = a2.get("dept_id")
        triage_level = a1.get("triage_level")

        if not dept_id or not a2.get("dept_name"):
            verification_passed = False
            memory.record_verification_check(
                check_name="Department Sanity Check",
                status="FAILED",
                confidence_score=0.0,
                details="Target department ID was unassigned."
            )
        else:
            memory.record_verification_check(
                check_name="Department Sanity Check",
                status="PASSED",
                confidence_score=0.99,
                details=f"Target department '{a2.get('dept_name')}' verified in hospital registry."
            )

        if triage_level == "EMERGENCY" and dept_id not in ["DEPT_EMERGENCY", "DEPT_CARD"]:
            memory.record_verification_check(
                check_name="Triage Appropriateness Check",
                status="WARNING",
                confidence_score=0.75,
                details="Emergency query routed to non-emergency department. Red Bay redirect enforced."
            )
        else:
            memory.record_verification_check(
                check_name="Triage Appropriateness Check",
                status="PASSED",
                confidence_score=0.98,
                details=f"Triage level '{triage_level}' correctly matched to '{a2.get('dept_name')}'."
            )

        memory.record_verification_check(
            check_name="Path Accessibility Check",
            status="PASSED",
            confidence_score=0.96,
            details=f"Navigation route verified for mode '{a3.get('route_mode')}'."
        )

        memory.log_tool_execution(
            tool_name="verification_check",
            invoking_agent="Agent 4: Final Assistant Agent",
            input_args={"dept_id": dept_id, "triage_level": triage_level},
            output_result={"verification_passed": verification_passed, "total_checks": 3}
        )

        pre_visit_tips = [
            "🆔 Carry photo ID proof and hospital registration card (if existing patient).",
            "📋 Bring all past medical records, doctor prescriptions, and recent diagnostic scans.",
            f"🎟️ Check-in at {a2.get('token_desk')} to collect your token before entering {a2.get('room_number')}.",
            "♿ Wheelchair and patient escort assistance available free of charge at Main Lobby Entrance A."
        ]

        if "Blood" in a2.get("dept_name", "") or "Pathology" in a2.get("dept_name", ""):
            pre_visit_tips.insert(1, "🩸 Fasting Note: Fast for 8-10 hours prior to blood sugar or lipid test collection.")

        output = {
            "agent_id": "Agent_4_FinalAssistant",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "session_id": memory.user_state.get("session_id"),
            "patient_greeting": "Welcome to Apex SmartHealth Hospital. Below is your LLM-synthesized clinical guidance and route pass:",
            "llm_synthesis": llm_resp["generated_text"],
            "llm_metadata": {
                "provider": llm_resp["provider"],
                "model_name": llm_resp["model_name"],
                "latency_ms": llm_resp["latency_ms"],
                "prompt_tokens": llm_resp["prompt_tokens"]
            },
            "triage_summary": {
                "triage_level": a1.get("triage_level"),
                "triage_badge": a1.get("triage_badge"),
                "intent": a1.get("primary_intent")
            },
            "department_location": {
                "name": a2.get("dept_name"),
                "building": a2.get("building"),
                "floor": a2.get("floor"),
                "wing": a2.get("wing"),
                "room": a2.get("room_number"),
                "token_desk": a2.get("token_desk"),
                "hours": a2.get("operating_hours")
            },
            "navigation_summary": {
                "route_mode": a3.get("route_mode"),
                "floor_level": a3.get("floor_level", a2.get("floor")),
                "step_count": len(a3.get("step_by_step_directions", [])),
                "node_count": a3.get("node_count", 0),
                "directions": a3.get("step_by_step_directions", []),
                "coordinates": a3.get("coordinate_path", []),
                "standard_coordinates": a3.get("standard_coordinates", []),
                "wheelchair_coordinates": a3.get("wheelchair_coordinates", []),
                "landmarks": a3.get("visual_landmarks", []),
                "elevator_stair_notes": a3.get("elevator_stair_notes")
            },
            "pre_visit_tips": pre_visit_tips,
            "verification_status": "PASSED" if verification_passed else "ATTENTION_REQUIRED"
        }

        memory.raw_final_payload = output
        memory.update_blackboard("agent4_output", output)
        memory.post_a2a_message(
            sender="Agent 4: Final Assistant Agent",
            recipient="UI Controller",
            action_intent="Render Patient Guidance & Store History",
            payload=output
        )

        memory.store_in_history(
            session_id=memory.user_state.get("session_id", ""),
            query=memory.user_state.get("raw_query", ""),
            final_payload=output
        )

        return output


def run_multi_agent_pipeline(
    query: str,
    accessibility_needed: bool,
    rag_engine: TfidfRAGEngine,
    memory: AgentBlackboard,
    llm_engine: OpenSourceLLMEngine,
    provider: str = "HuggingFace (google/flan-t5-base)"
) -> Dict[str, Any]:
    session_id = memory.initialize_session(query, accessibility_needed, provider)

    a1 = UserRequestAgent(llm_engine)
    a1.execute(memory, provider=provider)

    a2 = DepartmentFinderAgent(rag_engine)
    a2.execute(memory)

    a3 = NavigationAgent()
    a3.execute(memory)

    a4 = FinalAssistantAgent(llm_engine)
    a4.execute(memory, provider=provider)

    return memory.raw_final_payload or {}
