from __future__ import annotations

from iteach.graph import create_initial_state, teach_turn


def main() -> None:
    state = create_initial_state()
    print(f"Lesson: {state['lesson'].title}")
    print("Teach the AI student. Press Ctrl+C to exit.\n")

    while not state["passed"]:
        explanation = input("You: ").strip()
        if not explanation:
            continue

        state = teach_turn(state, explanation)
        print(f"Protege: {state['assistant_response']}")
        print(f"Progress: {len(state['mastered_concepts'])}/{len(state['lesson'].required_concepts)} concepts\n")

    print("Session complete.")


if __name__ == "__main__":
    main()
