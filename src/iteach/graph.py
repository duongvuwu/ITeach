from __future__ import annotations

from functools import lru_cache

from langgraph.graph import END, StateGraph

from iteach.agents import FactChecker, HeuristicFactChecker, ProtegeAgent
from iteach.lessons import BINARY_SEARCH_LESSON
from iteach.schemas import Concept, FactCheckerOutput, GraphState, KnowledgeGap, LessonModule, Message


EMPTY_EXPLANATION_RESPONSE = "Can you share your explanation when you're ready?"
GAP_SEVERITIES = {"low", "medium", "high"}


def create_initial_state(lesson: LessonModule = BINARY_SEARCH_LESSON) -> GraphState:
    _validate_lesson(lesson)
    return {
        "lesson": lesson,
        "messages": [],
        "mastered_concepts": [],
        "current_gaps": [],
        "contradictions": [],
        "attempts": 0,
        "passed": False,
        "assistant_response": "",
    }


def _validate_string_list(values: list[str], field_name: str, *, allow_empty: bool = False) -> None:
    if not isinstance(values, list) or (not allow_empty and not values):
        raise ValueError(f"Lesson {field_name} must be non-empty list[str].")
    for value in values:
        if not isinstance(value, str) or not value:
            raise ValueError(f"Lesson {field_name} must contain non-empty strings.")
        if value != value.strip():
            raise ValueError(f"Lesson {field_name} must not contain leading or trailing whitespace.")
    if len(set(values)) != len(values):
        raise ValueError(f"Lesson {field_name} must not contain duplicates.")


def _validate_concept(concept: Concept) -> None:
    if not isinstance(concept, Concept):
        raise ValueError("Lesson required_concepts must be list[Concept].")
    if not isinstance(concept.id, str) or not concept.id.strip():
        raise ValueError("Lesson concept id must be non-empty str.")
    if concept.id != concept.id.strip():
        raise ValueError("Lesson concept id must not contain leading or trailing whitespace.")
    if not isinstance(concept.name, str) or not concept.name.strip():
        raise ValueError("Lesson concept name must be non-empty str.")
    if not isinstance(concept.description, str) or not concept.description.strip():
        raise ValueError("Lesson concept description must be non-empty str.")
    _validate_string_list(concept.mastery_criteria, "concept mastery_criteria")
    _validate_string_list(concept.evidence_keywords, "concept evidence_keywords")
    _validate_string_list(concept.common_misconceptions, "concept common_misconceptions", allow_empty=True)
    if (
        isinstance(concept.min_keyword_matches, bool)
        or not isinstance(concept.min_keyword_matches, int)
        or concept.min_keyword_matches < 1
        or concept.min_keyword_matches > len(concept.evidence_keywords)
    ):
        raise ValueError("Lesson concept min_keyword_matches must be between 1 and evidence keyword count.")


def _validate_lesson(lesson: LessonModule) -> None:
    if not isinstance(lesson, LessonModule):
        raise ValueError("Lesson must be LessonModule.")
    if not isinstance(lesson.id, str) or not lesson.id.strip():
        raise ValueError("Lesson id must be non-empty str.")
    if lesson.id != lesson.id.strip():
        raise ValueError("Lesson id must not contain leading or trailing whitespace.")
    if not isinstance(lesson.title, str) or not lesson.title.strip():
        raise ValueError("Lesson title must be non-empty str.")
    if not isinstance(lesson.ground_truth, str) or not lesson.ground_truth.strip():
        raise ValueError("Lesson ground_truth must be non-empty str.")
    if not isinstance(lesson.required_concepts, list) or not lesson.required_concepts:
        raise ValueError("Lesson must define at least one required concept.")
    if not all(isinstance(concept, Concept) for concept in lesson.required_concepts):
        raise ValueError("Lesson required_concepts must be list[Concept].")

    concept_ids: list[str] = []
    for concept in lesson.required_concepts:
        _validate_concept(concept)
        concept_ids.append(concept.id)

    if len(set(concept_ids)) != len(concept_ids):
        raise ValueError("Lesson concept IDs must be unique.")


def _validate_knowledge_gap(gap: KnowledgeGap, required_concept_ids: set[str]) -> None:
    if not isinstance(gap.concept_id, str) or not gap.concept_id.strip():
        raise ValueError("Fact checker gap concept_id must be non-empty str.")
    if gap.concept_id not in required_concept_ids:
        raise ValueError("Fact checker gap concept_id must be a required concept ID.")
    if not isinstance(gap.concept_name, str) or not gap.concept_name.strip():
        raise ValueError("Fact checker gap concept_name must be non-empty str.")
    if not isinstance(gap.missing_criteria, list) or not all(
        isinstance(criteria, str) and bool(criteria.strip()) for criteria in gap.missing_criteria
    ):
        raise ValueError("Fact checker gap missing_criteria must be non-empty list[str].")
    if not isinstance(gap.prompt, str) or not gap.prompt.strip():
        raise ValueError("Fact checker gap prompt must be non-empty str.")
    if not isinstance(gap.severity, str) or gap.severity not in GAP_SEVERITIES:
        raise ValueError("Fact checker gap severity must be low, medium, or high.")


def _validate_fact_checker_output(result: FactCheckerOutput, state: GraphState) -> FactCheckerOutput:
    if not isinstance(result, FactCheckerOutput):
        raise ValueError("Fact checker output must be FactCheckerOutput.")
    if not isinstance(result.mastered_concepts, list) or not all(
        isinstance(concept_id, str) and bool(concept_id.strip()) for concept_id in result.mastered_concepts
    ):
        raise ValueError("Fact checker mastered_concepts must be non-empty list[str].")
    required_concept_ids = {concept.id for concept in state["lesson"].required_concepts}
    unknown_concept_ids = set(result.mastered_concepts) - required_concept_ids
    if unknown_concept_ids:
        raise ValueError("Fact checker mastered_concepts contains unknown concept IDs.")
    if not isinstance(result.gaps, list) or not all(isinstance(gap, KnowledgeGap) for gap in result.gaps):
        raise ValueError("Fact checker gaps must be list[KnowledgeGap].")
    for gap in result.gaps:
        _validate_knowledge_gap(gap, required_concept_ids)
    if not isinstance(result.contradictions, list) or not all(
        isinstance(contradiction, str) and bool(contradiction.strip())
        for contradiction in result.contradictions
    ):
        raise ValueError("Fact checker contradictions must be non-empty list[str].")
    if (
        isinstance(result.confidence, bool)
        or not isinstance(result.confidence, (int, float))
        or not 0.0 <= float(result.confidence) <= 1.0
    ):
        raise ValueError("Fact checker confidence must be between 0.0 and 1.0.")
    if not isinstance(result.should_pass, bool):
        raise ValueError("Fact checker should_pass must be bool.")
    if result.should_pass and result.gaps:
        raise ValueError("Fact checker cannot pass with gaps.")
    if result.should_pass and result.contradictions:
        raise ValueError("Fact checker cannot pass with contradictions.")
    if result.should_pass and not required_concept_ids.issubset(result.mastered_concepts):
        raise ValueError("Fact checker cannot pass without all required concept IDs.")
    return result


def _compile_graph(fact_checker: FactChecker):
    protege = ProtegeAgent()

    def fact_checker_node(state: GraphState) -> GraphState:
        result = _validate_fact_checker_output(fact_checker.evaluate(state), state)
        return {
            **state,
            "mastered_concepts": result.mastered_concepts,
            "current_gaps": result.gaps,
            "contradictions": result.contradictions,
            "passed": result.should_pass,
        }

    def state_manager_node(state: GraphState) -> GraphState:
        return {
            **state,
            "attempts": state["attempts"] + 1,
        }

    def protege_node(state: GraphState) -> GraphState:
        response = protege.respond(state)
        return {
            **state,
            "assistant_response": response,
            "messages": [*state["messages"], Message(role="assistant", content=response)],
        }

    def success_node(state: GraphState) -> GraphState:
        response = protege.respond(state)
        return {
            **state,
            "assistant_response": response,
            "messages": [*state["messages"], Message(role="assistant", content=response)],
        }

    def next_step(state: GraphState) -> str:
        return "done" if state["passed"] else "ask"

    workflow = StateGraph(GraphState)
    workflow.add_node("fact_checker", fact_checker_node)
    workflow.add_node("state_manager", state_manager_node)
    workflow.add_node("protege", protege_node)
    workflow.add_node("success", success_node)

    workflow.set_entry_point("fact_checker")
    workflow.add_edge("fact_checker", "state_manager")
    workflow.add_conditional_edges(
        "state_manager",
        next_step,
        {
            "ask": "protege",
            "done": "success",
        },
    )
    workflow.add_edge("protege", END)
    workflow.add_edge("success", END)

    return workflow.compile()


@lru_cache(maxsize=1)
def _build_default_graph():
    return _compile_graph(HeuristicFactChecker())


def build_graph(fact_checker: FactChecker | None = None):
    if fact_checker is None:
        return _build_default_graph()
    return _compile_graph(fact_checker)


def clear_default_graph_cache() -> None:
    _build_default_graph.cache_clear()


def _handle_empty_explanation(state: GraphState) -> GraphState:
    return {
        **state,
        "assistant_response": EMPTY_EXPLANATION_RESPONSE,
    }


def _append_user_message(state: GraphState, user_explanation: str) -> GraphState:
    return {
        **state,
        "messages": [*state["messages"], Message(role="user", content=user_explanation)],
    }


def teach_turn(state: GraphState, user_explanation: str) -> GraphState:
    if not user_explanation.strip():
        return _handle_empty_explanation(state)

    graph = build_graph()
    next_state = _append_user_message(state, user_explanation)
    return graph.invoke(next_state)
