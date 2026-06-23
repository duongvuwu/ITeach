from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, TypedDict


Role = Literal["user", "assistant"]
Severity = Literal["low", "medium", "high"]


@dataclass(frozen=True)
class Message:
    role: Role
    content: str


@dataclass(frozen=True)
class Concept:
    id: str
    name: str
    description: str
    mastery_criteria: list[str]
    evidence_keywords: list[str]
    common_misconceptions: list[str] = field(default_factory=list)
    min_keyword_matches: int = 1


@dataclass(frozen=True)
class LessonModule:
    id: str
    title: str
    ground_truth: str
    required_concepts: list[Concept]


@dataclass(frozen=True)
class KnowledgeGap:
    concept_id: str
    concept_name: str
    missing_criteria: list[str]
    prompt: str
    severity: Severity = "medium"


@dataclass(frozen=True)
class FactCheckerOutput:
    mastered_concepts: list[str]
    gaps: list[KnowledgeGap]
    contradictions: list[str]
    confidence: float
    should_pass: bool


class GraphState(TypedDict):
    lesson: LessonModule
    messages: list[Message]
    mastered_concepts: list[str]
    current_gaps: list[KnowledgeGap]
    contradictions: list[str]
    attempts: int
    passed: bool
    assistant_response: str
