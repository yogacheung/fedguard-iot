"""
LLM-based Incident Reporter.
Takes raw anomaly data and generated firewall rules, and uses an LLM to 
generate a structured, MITRE ATT&CK-tagged incident report.
"""

import logging
import os
import uuid
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from ..detection.autoencoder import AnomalyResult
from ..neutralization.firewall import FirewallRule

logger = logging.getLogger(__name__)


class IncidentReport(BaseModel):
    """Structured output for the incident report."""
    incident_id: str = Field(default_factory=lambda: f"INC-{str(uuid.uuid4())[:8].upper()}")
    timestamp: str
    device_id: str
    severity: str
    mitre_tactic: str
    mitre_technique: str
    summary: str
    indicators: List[str]
    recommended_actions: List[str]
    raw_score: float

    def to_dict(self) -> dict:
        return self.model_dump()


class IncidentReporter:
    """
    Uses LangChain to map anomalies to MITRE ATT&CK and explain them.
    """
    SYSTEM_PROMPT = (
        "You are an expert SOC Analyst and IoT Security specialist. "
        "Analyze the following network anomaly and automated mitigation response. "
        "Map the activity to the MITRE ATT&CK for ICS/IoT framework. "
        "Respond ONLY with a JSON object."
    )

    def __init__(self):
        self._llm = None
        self._chain = None
        self._setup_llm()

    def _setup_llm(self) -> None:
        """Initialize LangChain LLM based on available API keys."""
        openai_key = os.getenv("OPENAI_API_KEY", "")
        anthropic_key = os.getenv("ANTHROPIC_API_KEY", "")

        try:
            if anthropic_key:
                from langchain_anthropic import ChatAnthropic  # type: ignore
                self._llm = ChatAnthropic(
                    model="claude-3-5-sonnet-20241022",
                    api_key=anthropic_key,
                    temperature=0.1,
                )
            elif openai_key:
                from langchain_openai import ChatOpenAI  # type: ignore
                self._llm = ChatOpenAI(
                    model="gpt-4o-mini",
                    api_key=openai_key,
                    temperature=0.1,
                )
            else:
                logger.warning("No LLM API keys found. Falling back to mock reporting.")
                return

            from langchain_core.prompts import ChatPromptTemplate  # type: ignore
            prompt = ChatPromptTemplate.from_messages([
                ("system", self.SYSTEM_PROMPT),
                ("human", (
                    "Device: {device_id}\n"
                    "Anomaly Score: {score}\n"
                    "Feature vector snippet: {features}\n"
                    "Automated Action Taken: {action}\n\n"
                    "Provide a JSON response with these keys:\n"
                    "- severity (CRITICAL, HIGH, MEDIUM, LOW)\n"
                    "- mitre_tactic (e.g., TA0040 Impact)\n"
                    "- mitre_technique (e.g., T0814 Denial of Service)\n"
                    "- summary (1-2 sentences explaining what likely happened)\n"
                    "- indicators (list of strings, e.g., 'High packet rate')\n"
                    "- recommended_actions (list of strings for human analysts)"
                ))
            ])
            self._chain = prompt | self._llm

        except Exception as e:
            logger.error(f"Failed to initialize LLM: {e}. Using mock mode.")

    def generate_report(self, anomaly: AnomalyResult, rule: FirewallRule) -> IncidentReport:
        """Generate a report for the given anomaly and mitigation rule."""
        if self._chain:
            return self._generate_llm(anomaly, rule)
        return self._generate_mock(anomaly, rule)

    def _generate_llm(self, anomaly: AnomalyResult, rule: FirewallRule) -> IncidentReport:
        try:
            import json
            result = self._chain.invoke({
                "device_id": anomaly.device_id,
                "score": anomaly.score,
                "features": str(anomaly.features[:5]), # Just send a snippet to save tokens
                "action": rule.action
            })
            
            content = result.content if hasattr(result, "content") else str(result)
            content = content.strip()
            if content.startswith("```"):
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
            
            data = json.loads(content.strip())
            
            return IncidentReport(
                timestamp=anomaly.timestamp,
                device_id=anomaly.device_id,
                severity=data.get("severity", "MEDIUM"),
                mitre_tactic=data.get("mitre_tactic", "TA0040 Impact"),
                mitre_technique=data.get("mitre_technique", "T0831 Network Spoofing"),
                summary=data.get("summary", "Anomalous traffic detected."),
                indicators=data.get("indicators", []),
                recommended_actions=data.get("recommended_actions", []),
                raw_score=anomaly.score
            )
        except Exception as e:
            logger.error(f"LLM generation failed: {e}. Falling back to mock.")
            return self._generate_mock(anomaly, rule)

    def _generate_mock(self, anomaly: AnomalyResult, rule: FirewallRule) -> IncidentReport:
        """Generate a static report when LLMs are unavailable."""
        severity = "CRITICAL" if anomaly.score > 0.9 else "HIGH" if anomaly.score > 0.7 else "MEDIUM"
        
        # Simple heuristics based on rule action
        if rule.action == "BLOCK":
            tactic = "TA0040 Impact"
            tech = "T0814 Denial of Service"
            summary = "Device exhibits traffic patterns highly indicative of participating in a DDoS attack. Automated block applied."
        else:
            tactic = "TA0043 Collection"
            tech = "T0802 Automated Collection"
            summary = "Device exhibits unusual packet frequency or sizes, indicating potential unauthorized data collection."

        return IncidentReport(
            timestamp=anomaly.timestamp,
            device_id=anomaly.device_id,
            severity=severity,
            mitre_tactic=tactic,
            mitre_technique=tech,
            summary=summary,
            indicators=["Unusually high reconstruction error (MSE)", f"Score: {anomaly.score:.3f}"],
            recommended_actions=["Review firewall logs", "Inspect device firmware for tampering", "Rotate device credentials"],
            raw_score=anomaly.score
        )
