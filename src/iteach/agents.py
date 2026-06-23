from __future__ import annotations

import re
from typing import Protocol

from iteach.schemas import FactCheckerOutput, GraphState, KnowledgeGap


SENTENCE_BOUNDARIES = ".!?"
SEGMENT_BOUNDARIES = f"{SENTENCE_BOUNDARIES};"


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.casefold()).strip()


def _contains_keyword(text: str, keyword: str) -> bool:
    keyword = keyword.casefold()
    if any(char in keyword for char in " ()"):
        return keyword in text
    if keyword.isalpha():
        return re.search(rf"\b{re.escape(keyword)}(?:s|d|ed|ing)?\b", text) is not None
    return re.search(rf"\b{re.escape(keyword)}\b", text) is not None


def _keyword_spans(text: str, keyword: str) -> list[tuple[int, int]]:
    keyword = keyword.casefold()
    if any(char in keyword for char in " ()"):
        pattern = rf"(?<!\w){re.escape(keyword)}(?!\w)"
    elif keyword.isalpha():
        pattern = rf"\b{re.escape(keyword)}(?:s|d|ed|ing)?\b"
    else:
        pattern = rf"\b{re.escape(keyword)}\b"
    return [(match.start(), match.end()) for match in re.finditer(pattern, text)]


def _segment_start_before(text: str, start: int) -> int:
    boundary = max(text.rfind(mark, 0, start) for mark in SEGMENT_BOUNDARIES)
    return boundary + 1


def _has_nearby_negation_before(text: str, start: int) -> bool:
    segment_start = _segment_start_before(text, start)
    prefix = text[max(segment_start, start - 80) : start]
    return (
        re.search(
            r"\b(?:does not|doesn't|doesnt|do not|don't|dont|cannot|can't|can not|not|never)\b"
            r"(?:\W+\w+){0,6}\W*$",
            prefix,
        )
        is not None
    )


def _is_correction_context(text: str, start: int, end: int) -> bool:
    sentence_start = max(text.rfind(mark, 0, start) for mark in SENTENCE_BOUNDARIES) + 1
    sentence_end_candidates = [text.find(mark, end) for mark in SENTENCE_BOUNDARIES]
    sentence_end_positions = [position for position in sentence_end_candidates if position != -1]
    sentence_end = min(sentence_end_positions) if sentence_end_positions else len(text)
    prefix = text[max(sentence_start, start - 120) : start]
    suffix = text[end : min(sentence_end, end + 120)]

    if re.search(r"\bsome people think\b", prefix) and re.search(r"\bbut actually\b", suffix):
        return True
    return (
        re.search(r"\b(?:it is|it's|its)\s+wrong\s+to\s+say\b", prefix) is not None
        or re.search(r"\bnot\s+true\s+that\b", prefix) is not None
        or re.search(r"\ba\s+common\s+misconception\s+is\s+that\b", prefix) is not None
        or re.search(r"\ba\s+common\s+mistake\s+is\s+saying\b", prefix) is not None
    )


def _contains_unnegated_misconception(text: str, phrase: str) -> bool:
    return any(
        not _has_nearby_negation_before(text, start)
        and not _is_correction_context(text, start, end)
        for start, end in _keyword_spans(text, phrase)
    )


class FactChecker(Protocol):
    def evaluate(self, state: GraphState) -> FactCheckerOutput:
        """Evaluate the current teaching state and return structured rubric output."""


class HeuristicFactChecker(FactChecker):
    """Deterministic rubric evaluator used until an LLM fact-checker is plugged in."""

    def evaluate(self, state: GraphState) -> FactCheckerOutput:
        lesson = state["lesson"]
        user_messages = [msg for msg in state["messages"] if msg.role == "user"]
        explanation = _normalize(user_messages[-1].content if user_messages else "")
        previously_mastered = set(state["mastered_concepts"])
        mastered = set(previously_mastered)
        gaps: list[KnowledgeGap] = []
        contradictions: list[str] = []

        for concept in lesson.required_concepts:
            misconception_hits = [
                phrase
                for phrase in concept.common_misconceptions
                if _contains_unnegated_misconception(explanation, phrase)
            ]
            if misconception_hits:
                mastered.discard(concept.id)

            contradictions.extend(
                f"{concept.name}: possible misconception '{phrase}'" for phrase in misconception_hits
            )

            keyword_hits = [
                keyword
                for keyword in concept.evidence_keywords
                if _contains_keyword(explanation, keyword)
            ]

            if len(keyword_hits) >= concept.min_keyword_matches and not misconception_hits:
                mastered.add(concept.id)
                continue

            if concept.id not in mastered:
                gaps.append(
                    KnowledgeGap(
                        concept_id=concept.id,
                        concept_name=concept.name,
                        missing_criteria=concept.mastery_criteria,
                        prompt=self._make_gap_prompt(concept.name),
                        severity="high" if misconception_hits else "medium",
                    )
                )

        required_ids = {concept.id for concept in lesson.required_concepts}
        should_pass = required_ids.issubset(mastered) and not contradictions
        confidence = len(mastered & required_ids) / max(len(required_ids), 1)

        return FactCheckerOutput(
            mastered_concepts=sorted(mastered),
            gaps=gaps,
            contradictions=contradictions,
            confidence=confidence,
            should_pass=should_pass,
        )

    @staticmethod
    def _make_gap_prompt(concept_name: str) -> str:
        return f"Can you explain the part about {concept_name} in your own words?"


class ProtegeAgent:
    def respond(self, state: GraphState) -> str:
        if state["passed"]:
            return "I think I can explain it back now. Lesson mastered."

        contradictions = state["contradictions"]
        if contradictions:
            return (
                "I'm not sure I understood that part correctly. "
                f"Can you revisit this point: {contradictions[0]}?"
            )

        gaps = state["current_gaps"]
        if not gaps:
            return (
                "I'm still missing something, but I don't have a precise gap yet. "
                "Can you explain the key idea one more way?"
            )

        gap = gaps[0]
        return (
            "I'm still a little stuck. "
            f"{gap.prompt} "
            "I want to understand your reasoning, not just memorize the answer."
        )
