from __future__ import annotations

from iteach.schemas import Concept, LessonModule


BINARY_SEARCH_LESSON = LessonModule(
    id="binary-search",
    title="Binary Search",
    ground_truth=(
        "Binary search finds a target in a sorted search space by repeatedly "
        "checking the middle element and discarding the half that cannot contain "
        "the target. It maintains low and high boundaries, updates them based on "
        "comparison with the middle value, and stops when the target is found or "
        "the search interval becomes empty. Its time complexity is O(log n)."
    ),
    required_concepts=[
        Concept(
            id="sorted-input",
            name="Sorted input requirement",
            description="Binary search only works when the searched collection or search space is ordered.",
            mastery_criteria=[
                "States that the array/search space must be sorted or monotonic.",
            ],
            evidence_keywords=["sorted", "ordered", "monotonic"],
            common_misconceptions=["works on any array", "unsorted array"],
        ),
        Concept(
            id="middle-comparison",
            name="Middle comparison",
            description="The algorithm compares the target with the middle element.",
            mastery_criteria=[
                "Explains that each step checks the middle element.",
                "Explains that the comparison decides which side to keep.",
            ],
            evidence_keywords=["middle", "mid", "compare", "comparison"],
            min_keyword_matches=2,
        ),
        Concept(
            id="halve-search-space",
            name="Halving the search space",
            description="Each comparison removes about half of the remaining candidates.",
            mastery_criteria=[
                "Explains that one half of the search space is discarded after each comparison.",
            ],
            evidence_keywords=["half", "halve", "discard", "eliminate", "narrow"],
        ),
        Concept(
            id="termination",
            name="Termination condition",
            description="The search ends when the target is found or no candidates remain.",
            mastery_criteria=[
                "Mentions success when the target is found.",
                "Mentions failure when the interval becomes empty.",
            ],
            evidence_keywords=["found", "not found", "empty", "low", "high", "stop"],
            min_keyword_matches=2,
        ),
        Concept(
            id="complexity",
            name="Logarithmic time complexity",
            description="Binary search runs in logarithmic time because the search space halves each step.",
            mastery_criteria=[
                "Identifies the time complexity as O(log n) or logarithmic.",
            ],
            evidence_keywords=["o(log n)", "log n", "logarithmic"],
        ),
    ],
)


LESSONS = {
    BINARY_SEARCH_LESSON.id: BINARY_SEARCH_LESSON,
}
