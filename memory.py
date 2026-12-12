"""
Memory Module for Apex SmartHealth Hospital Navigation Assistant.
Implements the Agent Blackboard and Session State Container.
Tracks user state, Agent-to-Agent (A2A) messages, Tool execution logs, LLM logs, Verification checks, and Chat History.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional


@dataclass
class A2AMessage:
    sender: str
    recipient: str
    timestamp: str
    action_intent: str
    payload: Dict[str, Any]


@dataclass
class ToolExecutionLog:
    tool_name: str
    invoking_agent: str
    timestamp: str
    input_args: Dict[str, Any]
    output_result: Dict[str, Any]


@dataclass
class LLMInferenceLog:
    invoking_agent: str
    timestamp: str
    provider: str
    model_name: str
    latency_ms: int
    prompt_tokens: int
    prompt_text: str
    generated_text: str


@dataclass
class VerificationCheckResult:
    check_name: str
    status: str  # "PASSED", "WARNING", "FAILED"
    confidence_score: float
    details: str


class AgentBlackboard:
    """Shared Agent Blackboard / Session Memory for multi-agent coordination."""

    def __init__(self):
        self.user_state: Dict[str, Any] = {}
        self.a2a_message_queue: List[A2AMessage] = []
        self.tool_execution_logs: List[ToolExecutionLog] = []
        self.llm_inference_logs: List[LLMInferenceLog] = []
        self.verification_checks: List[VerificationCheckResult] = []
        self.blackboard_state: Dict[str, Any] = {}
        self.raw_final_payload: Optional[Dict[str, Any]] = None
        self.chat_history: List[Dict[str, Any]] = []

    def initialize_session(self, raw_query: str, accessibility_needed: bool = False, llm_provider: str = "HuggingFace (google/flan-t5-base)") -> str:
        session_id = f"SESS_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.user_state = {
            "session_id": session_id,
            "raw_query": raw_query,
            "accessibility_needed": accessibility_needed,
            "llm_provider": llm_provider,
            "start_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        }
        self.a2a_message_queue.clear()
        self.tool_execution_logs.clear()
        self.llm_inference_logs.clear()
        self.verification_checks.clear()
        self.blackboard_state.clear()
        self.raw_final_payload = None
        return session_id

    def post_a2a_message(
        self, sender: str, recipient: str, action_intent: str, payload: Dict[str, Any]
    ):
        msg = A2AMessage(
            sender=sender,
            recipient=recipient,
            timestamp=datetime.now().strftime("%H:%M:%S.%f")[:-3],
            action_intent=action_intent,
            payload=payload
        )
        self.a2a_message_queue.append(msg)

    def log_tool_execution(
        self, tool_name: str, invoking_agent: str, input_args: Dict[str, Any], output_result: Dict[str, Any]
    ):
        log = ToolExecutionLog(
            tool_name=tool_name,
            invoking_agent=invoking_agent,
            timestamp=datetime.now().strftime("%H:%M:%S.%f")[:-3],
            input_args=input_args,
            output_result=output_result
        )
        self.tool_execution_logs.append(log)

    def log_llm_inference(
        self, invoking_agent: str, provider: str, model_name: str, latency_ms: int, prompt_tokens: int, prompt_text: str, generated_text: str
    ):
        log = LLMInferenceLog(
            invoking_agent=invoking_agent,
            timestamp=datetime.now().strftime("%H:%M:%S.%f")[:-3],
            provider=provider,
            model_name=model_name,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            prompt_text=prompt_text,
            generated_text=generated_text
        )
        self.llm_inference_logs.append(log)

    def record_verification_check(
        self, check_name: str, status: str, confidence_score: float, details: str
    ):
        check = VerificationCheckResult(
            check_name=check_name,
            status=status,
            confidence_score=confidence_score,
            details=details
        )
        self.verification_checks.append(check)

    def update_blackboard(self, key: str, value: Any):
        self.blackboard_state[key] = value

    def store_in_history(self, session_id: str, query: str, final_payload: Dict[str, Any]):
        dept_name = final_payload.get("department_location", {}).get("name", " OPD")
        triage = final_payload.get("triage_summary", {}).get("triage_level", "ROUTINE")
        
        entry = {
            "session_id": session_id,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "query": query,
            "summary": f"{dept_name} [{triage}]",
            "payload": final_payload,
            "blackboard_data": dict(self.blackboard_state),
            "a2a_messages": list(self.a2a_message_queue),
            "tool_logs": list(self.tool_execution_logs),
            "llm_logs": list(self.llm_inference_logs),
            "verification_checks": list(self.verification_checks)
        }
        self.chat_history.insert(0, entry)

    def get_blackboard(self) -> Dict[str, Any]:
        return {
            "user_state": self.user_state,
            "blackboard_data": self.blackboard_state,
            "total_a2a_messages": len(self.a2a_message_queue),
            "total_tool_calls": len(self.tool_execution_logs),
            "total_llm_inferences": len(self.llm_inference_logs),
            "total_verifications": len(self.verification_checks)
        }
