from rag.state import blank_state


def test_blank_state_returns_independent_lists() -> None:
    first = blank_state("first")
    second = blank_state("second")

    first["docs"].append("changed")  # type: ignore[arg-type]

    assert second["docs"] == []
    assert second["question"] == "second"

