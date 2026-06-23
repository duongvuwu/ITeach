from __future__ import annotations

from iteach.agents import FactChecker
from iteach.graph import _append_user_message, _handle_empty_explanation, build_graph, create_initial_state
from iteach.lessons import BINARY_SEARCH_LESSON
from iteach.schemas import GraphState, LessonModule


class TeachingSession:
    def __init__(
        self,
        lesson: LessonModule = BINARY_SEARCH_LESSON,
        fact_checker: FactChecker | None = None,
    ) -> None:
        self.state = create_initial_state(lesson)
        self._graph = build_graph(fact_checker)

    def teach(self, user_explanation: str) -> GraphState:
        if not user_explanation.strip():
            self.state = _handle_empty_explanation(self.state)
            return self.state

        next_state = _append_user_message(self.state, user_explanation)
        self.state = self._graph.invoke(next_state)
        return self.state
