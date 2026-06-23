import pytest

from iteach.graph import build_graph, clear_default_graph_cache, create_initial_state, teach_turn
from iteach.schemas import Concept, FactCheckerOutput, GraphState, KnowledgeGap, LessonModule, Message


COMPLETE_EXPLANATION = (
    "Binary search works on a sorted array. It compares the target with "
    "the middle element, then discards half of the search space by moving "
    "low or high. It stops when the target is found or the interval is "
    "empty and not found. Because the space halves each step, it is O(log n)."
)


def make_fake_lesson(*concept_ids: str) -> LessonModule:
    return LessonModule(
        id="fake-lesson",
        title="Fake Lesson",
        ground_truth="Fake ground truth.",
        required_concepts=[
            Concept(
                id=concept_id,
                name=f"Fake concept {concept_id}",
                description="A fake concept.",
                mastery_criteria=["Mention the fake concept."],
                evidence_keywords=[concept_id],
            )
            for concept_id in concept_ids
        ],
    )


def make_valid_concept(**overrides) -> Concept:
    values = {
        "id": "valid-concept",
        "name": "Valid concept",
        "description": "A valid concept.",
        "mastery_criteria": ["Mention valid evidence."],
        "evidence_keywords": ["valid"],
        "common_misconceptions": [],
        "min_keyword_matches": 1,
    }
    values.update(overrides)
    return Concept(**values)


def binary_search_concept_ids() -> list[str]:
    return [concept.id for concept in create_initial_state()["lesson"].required_concepts]


class PassingFakeFactChecker:
    def __init__(self, concept_id: str = "fake-concept") -> None:
        self.calls = 0
        self.concept_id = concept_id

    def evaluate(self, state: GraphState) -> FactCheckerOutput:
        self.calls += 1
        return FactCheckerOutput(
            mastered_concepts=[self.concept_id],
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
                    concept_id="fake-gap",
                    concept_name="Fake gap",
                    missing_criteria=["Explain the fake concept."],
                    prompt="Can you explain the fake gap?",
                    severity="medium",
                )
            ],
            contradictions=[],
            confidence=0.0,
            should_pass=False,
        )


class MalformedFakeFactChecker:
    def __init__(self, output: FactCheckerOutput) -> None:
        self.output = output

    def evaluate(self, state: GraphState) -> FactCheckerOutput:
        return self.output


def test_incomplete_explanation_gets_follow_up_question():
    state = create_initial_state()

    state = teach_turn(state, "Binary search checks the middle item.")

    assert not state["passed"]
    assert state["current_gaps"]
    assert "stuck" in state["assistant_response"]


def test_empty_input_gets_follow_up_question():
    state = create_initial_state()

    state = teach_turn(state, "")

    assert not state["passed"]
    assert state["attempts"] == 0
    assert not state["messages"]
    assert not state["current_gaps"]
    assert not state["contradictions"]
    assert "Lesson mastered" not in state["assistant_response"]
    assert "explanation" in state["assistant_response"]


def test_whitespace_input_does_not_change_partial_state():
    state = create_initial_state()
    state = teach_turn(state, "Binary search checks the middle item.")
    attempts = state["attempts"]
    messages = state["messages"]
    mastered_concepts = state["mastered_concepts"]
    current_gaps = state["current_gaps"]
    contradictions = state["contradictions"]

    state = teach_turn(state, "   \n\t  ")

    assert state["attempts"] == attempts
    assert state["messages"] == messages
    assert state["mastered_concepts"] == mastered_concepts
    assert state["current_gaps"] == current_gaps
    assert state["contradictions"] == contradictions
    assert "Lesson mastered" not in state["assistant_response"]
    assert "explanation" in state["assistant_response"]


def test_empty_input_after_passed_does_not_count_as_attempt():
    state = create_initial_state()
    state = teach_turn(state, COMPLETE_EXPLANATION)
    attempts = state["attempts"]
    messages = state["messages"]
    mastered_concepts = state["mastered_concepts"]
    current_gaps = state["current_gaps"]
    contradictions = state["contradictions"]

    state = teach_turn(state, "")

    assert state["passed"]
    assert state["attempts"] == attempts
    assert state["messages"] == messages
    assert state["mastered_concepts"] == mastered_concepts
    assert state["current_gaps"] == current_gaps
    assert state["contradictions"] == contradictions
    assert "Lesson mastered" not in state["assistant_response"]
    assert "explanation" in state["assistant_response"]


def test_complete_explanation_passes_lesson():
    state = create_initial_state()

    state = teach_turn(state, COMPLETE_EXPLANATION)

    assert state["passed"]
    assert not state["current_gaps"]
    assert len(state["mastered_concepts"]) == len(state["lesson"].required_concepts)


def test_later_correction_clears_previous_contradiction():
    state = create_initial_state()

    state = teach_turn(state, "Binary search works on any array by checking the middle.")

    assert not state["passed"]
    assert state["contradictions"]

    state = teach_turn(state, COMPLETE_EXPLANATION)

    assert state["passed"]
    assert not state["contradictions"]
    assert "Lesson mastered" in state["assistant_response"]


def test_contradiction_demotes_previously_mastered_concept():
    state = create_initial_state()
    state = teach_turn(state, COMPLETE_EXPLANATION)

    state = teach_turn(state, "Actually, binary search works on any array.")

    assert not state["passed"]
    assert "sorted-input" not in state["mastered_concepts"]
    assert state["current_gaps"]
    assert state["contradictions"]
    assert "Lesson mastered" not in state["assistant_response"]
    assert "revisit this point" in state["assistant_response"]


def test_negated_misconception_does_not_create_contradiction():
    examples = [
        "Binary search does not work on any array; it requires sorted data.",
        "Binary search doesn't work on any array; it requires sorted data.",
        "Binary search does not work on an unsorted array; it needs sorted data.",
        "Binary search should not work on an unsorted array; it needs sorted data.",
    ]

    for explanation in examples:
        state = create_initial_state()
        state = teach_turn(state, COMPLETE_EXPLANATION)
        state = teach_turn(state, explanation)

        assert state["passed"]
        assert "sorted-input" in state["mastered_concepts"]
        assert not state["contradictions"]


def test_negation_does_not_cross_sentence_boundary():
    state = create_initial_state()
    state = teach_turn(state, COMPLETE_EXPLANATION)

    state = teach_turn(state, "Binary search does not need extra memory. It works on any array.")

    assert not state["passed"]
    assert "sorted-input" not in state["mastered_concepts"]
    assert state["contradictions"]


def test_correction_contrast_does_not_create_contradiction():
    examples = [
        "Some people think it works on any array, but actually it requires sorted data.",
        "It is wrong to say binary search works on any array; it requires sorted data.",
        "It is not true that binary search works on any array; it requires sorted data.",
        "A common misconception is that binary search works on any array; it really requires sorted data.",
        "A common mistake is saying binary search works on any array; it requires sorted data.",
    ]

    for explanation in examples:
        state = create_initial_state()
        state = teach_turn(state, COMPLETE_EXPLANATION)
        state = teach_turn(state, explanation)

        assert state["passed"]
        assert "sorted-input" in state["mastered_concepts"]
        assert not state["contradictions"]


def test_misconception_phrase_requires_word_boundaries():
    state = create_initial_state()
    state = teach_turn(state, COMPLETE_EXPLANATION)

    state = teach_turn(state, "This phrase is preworks on any arraysuffix, not a real claim.")

    assert state["passed"]
    assert "sorted-input" in state["mastered_concepts"]
    assert not state["contradictions"]


def test_demoted_concept_can_be_mastered_again_after_correction():
    state = create_initial_state()
    state = teach_turn(state, COMPLETE_EXPLANATION)
    state = teach_turn(state, "Actually, binary search works on any array.")

    assert not state["passed"]
    assert "sorted-input" not in state["mastered_concepts"]

    state = teach_turn(state, "Correction: binary search requires a sorted array.")

    assert state["passed"]
    assert "sorted-input" in state["mastered_concepts"]
    assert not state["contradictions"]
    assert "Lesson mastered" in state["assistant_response"]


def test_build_graph_is_cached_between_turns():
    clear_default_graph_cache()

    first_graph = build_graph()
    second_graph = build_graph()

    assert first_graph is second_graph


def test_build_graph_can_inject_fact_checker():
    fake_fact_checker = PassingFakeFactChecker()
    graph = build_graph(fake_fact_checker)
    state = {
        **create_initial_state(make_fake_lesson("fake-concept")),
        "messages": [Message(role="user", content="This would not pass the heuristic.")],
    }

    state = graph.invoke(state)

    assert fake_fact_checker.calls == 1
    assert state["passed"]
    assert state["mastered_concepts"] == ["fake-concept"]
    assert state["attempts"] == 1
    assert "Lesson mastered" in state["assistant_response"]


def test_injected_failing_fact_checker_routes_to_protege():
    fake_fact_checker = FailingFakeFactChecker()
    graph = build_graph(fake_fact_checker)
    state = {
        **create_initial_state(make_fake_lesson("fake-gap")),
        "messages": [Message(role="user", content="Force a fake gap.")],
    }

    state = graph.invoke(state)

    assert fake_fact_checker.calls == 1
    assert not state["passed"]
    assert state["current_gaps"][0].concept_id == "fake-gap"
    assert state["attempts"] == 1
    assert "Lesson mastered" not in state["assistant_response"]
    assert "Can you explain the fake gap?" in state["assistant_response"]


def test_injected_fact_checkers_do_not_reuse_graph_or_checker():
    first_checker = PassingFakeFactChecker("first-fake-concept")
    second_checker = PassingFakeFactChecker("second-fake-concept")

    first_graph = build_graph(first_checker)
    second_graph = build_graph(second_checker)

    first_state = first_graph.invoke(
        {
            **create_initial_state(make_fake_lesson("first-fake-concept")),
            "messages": [Message(role="user", content="Use first checker.")],
        }
    )
    second_state = second_graph.invoke(
        {
            **create_initial_state(make_fake_lesson("second-fake-concept")),
            "messages": [Message(role="user", content="Use second checker.")],
        }
    )

    assert first_graph is not second_graph
    assert first_checker.calls == 1
    assert second_checker.calls == 1
    assert first_state["mastered_concepts"] == ["first-fake-concept"]
    assert second_state["mastered_concepts"] == ["second-fake-concept"]


def test_fact_checker_output_rejects_invalid_confidence():
    graph = build_graph(
        MalformedFakeFactChecker(
            FactCheckerOutput(
                mastered_concepts=[],
                gaps=[],
                contradictions=[],
                confidence=1.5,
                should_pass=False,
            )
        )
    )

    with pytest.raises(ValueError, match="confidence"):
        graph.invoke(
            {
                **create_initial_state(),
                "messages": [Message(role="user", content="Malformed confidence.")],
            }
        )


def test_fact_checker_output_rejects_non_list_mastered_concepts():
    graph = build_graph(
        MalformedFakeFactChecker(
            FactCheckerOutput(
                mastered_concepts="fake-concept",
                gaps=[],
                contradictions=[],
                confidence=0.0,
                should_pass=False,
            )
        )
    )

    with pytest.raises(ValueError, match="mastered_concepts"):
        graph.invoke(
            {
                **create_initial_state(),
                "messages": [Message(role="user", content="Malformed mastery.")],
            }
        )


def test_fact_checker_output_rejects_invalid_gap_item():
    graph = build_graph(
        MalformedFakeFactChecker(
            FactCheckerOutput(
                mastered_concepts=[],
                gaps=["not-a-gap"],
                contradictions=[],
                confidence=0.0,
                should_pass=False,
            )
        )
    )

    with pytest.raises(ValueError, match="gaps"):
        graph.invoke(
            {
                **create_initial_state(),
                "messages": [Message(role="user", content="Malformed gap.")],
            }
        )


def test_fact_checker_output_rejects_pass_with_gaps():
    graph = build_graph(
        MalformedFakeFactChecker(
            FactCheckerOutput(
                mastered_concepts=binary_search_concept_ids(),
                gaps=[
                    KnowledgeGap(
                        concept_id="fake-gap",
                        concept_name="Fake gap",
                        missing_criteria=["Explain the fake concept."],
                        prompt="Can you explain the fake gap?",
                        severity="medium",
                    )
                ],
                contradictions=[],
                confidence=1.0,
                should_pass=True,
            )
        )
    )

    with pytest.raises(ValueError, match="pass with gaps"):
        graph.invoke(
            {
                **create_initial_state(make_fake_lesson(*binary_search_concept_ids(), "fake-gap")),
                "messages": [Message(role="user", content="Pass with gap.")],
            }
        )


def test_fact_checker_output_rejects_pass_with_contradictions():
    graph = build_graph(
        MalformedFakeFactChecker(
            FactCheckerOutput(
                mastered_concepts=binary_search_concept_ids(),
                gaps=[],
                contradictions=["Still contradictory."],
                confidence=1.0,
                should_pass=True,
            )
        )
    )

    with pytest.raises(ValueError, match="pass with contradictions"):
        graph.invoke(
            {
                **create_initial_state(),
                "messages": [Message(role="user", content="Pass with contradiction.")],
            }
        )


def test_fact_checker_output_rejects_invalid_gap_severity():
    graph = build_graph(
        MalformedFakeFactChecker(
            FactCheckerOutput(
                mastered_concepts=[],
                gaps=[
                    KnowledgeGap(
                        concept_id="fake-gap",
                        concept_name="Fake gap",
                        missing_criteria=["Explain the fake concept."],
                        prompt="Can you explain the fake gap?",
                        severity="critical",
                    )
                ],
                contradictions=[],
                confidence=0.0,
                should_pass=False,
            )
        )
    )

    with pytest.raises(ValueError, match="severity"):
        graph.invoke(
            {
                **create_initial_state(make_fake_lesson("fake-gap")),
                "messages": [Message(role="user", content="Malformed gap severity.")],
            }
        )


def test_fact_checker_output_rejects_invalid_gap_missing_criteria():
    graph = build_graph(
        MalformedFakeFactChecker(
            FactCheckerOutput(
                mastered_concepts=[],
                gaps=[
                    KnowledgeGap(
                        concept_id="fake-gap",
                        concept_name="Fake gap",
                        missing_criteria="Explain the fake concept.",
                        prompt="Can you explain the fake gap?",
                        severity="medium",
                    )
                ],
                contradictions=[],
                confidence=0.0,
                should_pass=False,
            )
        )
    )

    with pytest.raises(ValueError, match="missing_criteria"):
        graph.invoke(
            {
                **create_initial_state(make_fake_lesson("fake-gap")),
                "messages": [Message(role="user", content="Malformed gap criteria.")],
            }
        )


def test_fact_checker_output_rejects_unknown_mastered_concept():
    graph = build_graph(
        MalformedFakeFactChecker(
            FactCheckerOutput(
                mastered_concepts=["unknown-concept"],
                gaps=[],
                contradictions=[],
                confidence=1.0,
                should_pass=True,
            )
        )
    )

    with pytest.raises(ValueError, match="unknown concept IDs"):
        graph.invoke(
            {
                **create_initial_state(),
                "messages": [Message(role="user", content="Unknown concept.")],
            }
        )


def test_fact_checker_output_rejects_pass_without_all_required_concepts():
    graph = build_graph(
        MalformedFakeFactChecker(
            FactCheckerOutput(
                mastered_concepts=["only-concept"],
                gaps=[],
                contradictions=[],
                confidence=1.0,
                should_pass=True,
            )
        )
    )

    with pytest.raises(ValueError, match="all required concept IDs"):
        graph.invoke(
            {
                **create_initial_state(make_fake_lesson("only-concept", "missing-concept")),
                "messages": [Message(role="user", content="Incomplete pass.")],
            }
        )


def test_fact_checker_output_rejects_empty_mastered_concept_id():
    graph = build_graph(
        MalformedFakeFactChecker(
            FactCheckerOutput(
                mastered_concepts=[""],
                gaps=[],
                contradictions=[],
                confidence=0.0,
                should_pass=False,
            )
        )
    )

    with pytest.raises(ValueError, match="mastered_concepts"):
        graph.invoke(
            {
                **create_initial_state(),
                "messages": [Message(role="user", content="Empty mastered ID.")],
            }
        )


def test_fact_checker_output_rejects_empty_contradiction():
    graph = build_graph(
        MalformedFakeFactChecker(
            FactCheckerOutput(
                mastered_concepts=[],
                gaps=[],
                contradictions=[""],
                confidence=0.0,
                should_pass=False,
            )
        )
    )

    with pytest.raises(ValueError, match="contradictions"):
        graph.invoke(
            {
                **create_initial_state(),
                "messages": [Message(role="user", content="Empty contradiction.")],
            }
        )


def test_fact_checker_output_rejects_empty_gap_missing_criteria_item():
    graph = build_graph(
        MalformedFakeFactChecker(
            FactCheckerOutput(
                mastered_concepts=[],
                gaps=[
                    KnowledgeGap(
                        concept_id="fake-gap",
                        concept_name="Fake gap",
                        missing_criteria=[""],
                        prompt="Can you explain the fake gap?",
                        severity="medium",
                    )
                ],
                contradictions=[],
                confidence=0.0,
                should_pass=False,
            )
        )
    )

    with pytest.raises(ValueError, match="missing_criteria"):
        graph.invoke(
            {
                **create_initial_state(make_fake_lesson("fake-gap")),
                "messages": [Message(role="user", content="Empty gap criteria.")],
            }
        )


def test_fact_checker_output_rejects_unknown_gap_concept_id():
    graph = build_graph(
        MalformedFakeFactChecker(
            FactCheckerOutput(
                mastered_concepts=[],
                gaps=[
                    KnowledgeGap(
                        concept_id="off-rubric-gap",
                        concept_name="Off rubric gap",
                        missing_criteria=["Explain the off-rubric concept."],
                        prompt="Can you explain this off-rubric concept?",
                        severity="medium",
                    )
                ],
                contradictions=[],
                confidence=0.0,
                should_pass=False,
            )
        )
    )

    with pytest.raises(ValueError, match="required concept ID"):
        graph.invoke(
            {
                **create_initial_state(make_fake_lesson("known-gap")),
                "messages": [Message(role="user", content="Off-rubric gap.")],
            }
        )


def test_create_initial_state_rejects_empty_lesson():
    empty_lesson = LessonModule(
        id="empty-lesson",
        title="Empty Lesson",
        ground_truth="No concepts.",
        required_concepts=[],
    )

    with pytest.raises(ValueError, match="at least one required concept"):
        create_initial_state(empty_lesson)


def test_create_initial_state_rejects_duplicate_concept_ids():
    lesson = LessonModule(
        id="duplicate-lesson",
        title="Duplicate Lesson",
        ground_truth="Duplicate concept IDs.",
        required_concepts=[
            make_valid_concept(id="same-id", name="First concept"),
            make_valid_concept(id="same-id", name="Second concept"),
        ],
    )

    with pytest.raises(ValueError, match="unique"):
        create_initial_state(lesson)


def test_create_initial_state_rejects_empty_concept_id():
    lesson = LessonModule(
        id="empty-concept-id-lesson",
        title="Empty Concept ID Lesson",
        ground_truth="A concept has no ID.",
        required_concepts=[make_valid_concept(id="")],
    )

    with pytest.raises(ValueError, match="concept id"):
        create_initial_state(lesson)


def test_create_initial_state_rejects_empty_evidence_keywords():
    lesson = LessonModule(
        id="empty-keywords-lesson",
        title="Empty Keywords Lesson",
        ground_truth="A concept has no evidence keywords.",
        required_concepts=[make_valid_concept(evidence_keywords=[])],
    )

    with pytest.raises(ValueError, match="evidence_keywords"):
        create_initial_state(lesson)


def test_create_initial_state_rejects_invalid_min_keyword_matches():
    lesson = LessonModule(
        id="bad-min-keywords-lesson",
        title="Bad Min Keywords Lesson",
        ground_truth="Minimum keyword matches is too high.",
        required_concepts=[make_valid_concept(evidence_keywords=["valid"], min_keyword_matches=2)],
    )

    with pytest.raises(ValueError, match="min_keyword_matches"):
        create_initial_state(lesson)


def test_create_initial_state_rejects_duplicate_evidence_keywords():
    lesson = LessonModule(
        id="duplicate-keywords-lesson",
        title="Duplicate Keywords Lesson",
        ground_truth="A concept has duplicate evidence keywords.",
        required_concepts=[make_valid_concept(evidence_keywords=["valid", "valid"])],
    )

    with pytest.raises(ValueError, match="evidence_keywords.*duplicates"):
        create_initial_state(lesson)


def test_create_initial_state_rejects_duplicate_mastery_criteria():
    lesson = LessonModule(
        id="duplicate-criteria-lesson",
        title="Duplicate Criteria Lesson",
        ground_truth="A concept has duplicate mastery criteria.",
        required_concepts=[
            make_valid_concept(
                mastery_criteria=["Mention valid evidence.", "Mention valid evidence."],
                evidence_keywords=["valid", "evidence"],
            )
        ],
    )

    with pytest.raises(ValueError, match="mastery_criteria.*duplicates"):
        create_initial_state(lesson)


def test_create_initial_state_rejects_whitespace_padded_concept_id():
    lesson = LessonModule(
        id="padded-concept-id-lesson",
        title="Padded Concept ID Lesson",
        ground_truth="A concept ID has extra whitespace.",
        required_concepts=[make_valid_concept(id=" valid-concept ")],
    )

    with pytest.raises(ValueError, match="concept id.*whitespace"):
        create_initial_state(lesson)


def test_create_initial_state_rejects_whitespace_padded_evidence_keyword():
    lesson = LessonModule(
        id="padded-keyword-lesson",
        title="Padded Keyword Lesson",
        ground_truth="An evidence keyword has extra whitespace.",
        required_concepts=[make_valid_concept(evidence_keywords=[" valid"])],
    )

    with pytest.raises(ValueError, match="evidence_keywords.*whitespace"):
        create_initial_state(lesson)
