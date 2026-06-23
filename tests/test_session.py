from iteach.graph import create_initial_state, teach_turn
from iteach.lessons import BINARY_SEARCH_LESSON
from iteach.schemas import Concept, FactCheckerOutput, GraphState, KnowledgeGap, LessonModule
from iteach.session import TeachingSession


COMPLETE_EXPLANATION = (
    "Binary search works on a sorted array. It compares the target with "
    "the middle element, then discards half of the search space by moving "
    "low or high. It stops when the target is found or the interval is "
    "empty and not found. Because the space halves each step, it is O(log n)."
)


class PassingFakeFactChecker:
    def __init__(self) -> None:
        self.calls = 0

    def evaluate(self, state: GraphState) -> FactCheckerOutput:
        self.calls += 1
        return FactCheckerOutput(
            mastered_concepts=["session-fake-concept"],
            gaps=[],
            contradictions=[],
            confidence=1.0,
            should_pass=True,
        )


class FailingFakeFactChecker:
    def __init__(self) -> None:
        self.calls = 0

    def evaluate(self, state: GraphState) -> FactCheckerOutput:
        self.calls += 1
        return FactCheckerOutput(
            mastered_concepts=[],
            gaps=[
                KnowledgeGap(
                    concept_id="session-fake-gap",
                    concept_name="Session fake gap",
                    missing_criteria=["Explain the session fake concept."],
                    prompt="Can you explain the session fake gap?",
                    severity="medium",
                )
            ],
            contradictions=[],
            confidence=0.0,
            should_pass=False,
        )


def test_default_session_passes_complete_explanation():
    session = TeachingSession()

    state = session.teach(COMPLETE_EXPLANATION)

    assert state is session.state
    assert state["passed"]
    assert not state["current_gaps"]
    assert "Lesson mastered" in state["assistant_response"]


def test_session_can_use_custom_passing_fact_checker():
    fact_checker = PassingFakeFactChecker()
    lesson = LessonModule(
        id="session-fake-lesson",
        title="Session Fake Lesson",
        ground_truth="Session fake ground truth.",
        required_concepts=[
            Concept(
                id="session-fake-concept",
                name="Session fake concept",
                description="A session fake concept.",
                mastery_criteria=["Mention the session fake concept."],
                evidence_keywords=["session"],
            )
        ],
    )
    session = TeachingSession(lesson=lesson, fact_checker=fact_checker)

    state = session.teach("This would not pass the heuristic.")

    assert fact_checker.calls == 1
    assert state["passed"]
    assert state["mastered_concepts"] == ["session-fake-concept"]
    assert "Lesson mastered" in state["assistant_response"]


def test_session_can_use_custom_failing_fact_checker():
    fact_checker = FailingFakeFactChecker()
    lesson = LessonModule(
        id="session-fake-lesson",
        title="Session Fake Lesson",
        ground_truth="Session fake ground truth.",
        required_concepts=[
            Concept(
                id="session-fake-gap",
                name="Session fake gap",
                description="A session fake gap.",
                mastery_criteria=["Explain the session fake gap."],
                evidence_keywords=["session"],
            )
        ],
    )
    session = TeachingSession(lesson=lesson, fact_checker=fact_checker)

    state = session.teach("Force a session fake gap.")

    assert fact_checker.calls == 1
    assert not state["passed"]
    assert state["current_gaps"][0].concept_id == "session-fake-gap"
    assert "Lesson mastered" not in state["assistant_response"]
    assert "Can you explain the session fake gap?" in state["assistant_response"]


def test_session_empty_input_does_not_change_learning_state():
    session = TeachingSession()
    session.teach("Binary search checks the middle item.")
    attempts = session.state["attempts"]
    messages = session.state["messages"]
    mastered_concepts = session.state["mastered_concepts"]
    current_gaps = session.state["current_gaps"]
    contradictions = session.state["contradictions"]

    state = session.teach("   \n\t  ")

    assert state is session.state
    assert state["attempts"] == attempts
    assert state["messages"] == messages
    assert state["mastered_concepts"] == mastered_concepts
    assert state["current_gaps"] == current_gaps
    assert state["contradictions"] == contradictions
    assert "Lesson mastered" not in state["assistant_response"]
    assert "explanation" in state["assistant_response"]


def test_session_empty_input_after_passed_does_not_change_learning_state():
    session = TeachingSession()
    session.teach(COMPLETE_EXPLANATION)
    attempts = session.state["attempts"]
    messages = session.state["messages"]
    mastered_concepts = session.state["mastered_concepts"]
    current_gaps = session.state["current_gaps"]
    contradictions = session.state["contradictions"]

    state = session.teach("")

    assert state["passed"]
    assert state["attempts"] == attempts
    assert state["messages"] == messages
    assert state["mastered_concepts"] == mastered_concepts
    assert state["current_gaps"] == current_gaps
    assert state["contradictions"] == contradictions
    assert "Lesson mastered" not in state["assistant_response"]
    assert "explanation" in state["assistant_response"]


def test_session_keeps_custom_lesson_in_state():
    lesson = LessonModule(
        id="custom-lesson",
        title="Custom Lesson",
        ground_truth="A tiny custom lesson.",
        required_concepts=[
            Concept(
                id="custom-concept",
                name="Custom concept",
                description="A custom concept.",
                mastery_criteria=["Mention custom evidence."],
                evidence_keywords=["custom"],
            )
        ],
    )

    session = TeachingSession(lesson=lesson)

    assert session.state["lesson"] == lesson
    assert session.state["lesson"] != BINARY_SEARCH_LESSON


def test_session_teaches_against_custom_lesson_rubric():
    lesson = LessonModule(
        id="custom-lesson",
        title="Custom Lesson",
        ground_truth="A tiny custom lesson.",
        required_concepts=[
            Concept(
                id="custom-concept",
                name="Custom concept",
                description="A custom concept.",
                mastery_criteria=["Mention custom evidence."],
                evidence_keywords=["custom"],
            )
        ],
    )
    session = TeachingSession(lesson=lesson)

    state = session.teach("This explanation includes the custom evidence.")

    assert state["passed"]
    assert state["mastered_concepts"] == ["custom-concept"]
    assert "Lesson mastered" in state["assistant_response"]


def test_empty_input_parity_between_teach_turn_and_session():
    state = create_initial_state()
    session = TeachingSession()

    turn_state = teach_turn(state, "  ")
    session_state = session.teach("  ")

    assert session_state == turn_state
