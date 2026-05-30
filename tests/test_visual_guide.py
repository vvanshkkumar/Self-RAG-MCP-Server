from __future__ import annotations

from pathlib import Path

GUIDE = Path("docs/langgraph-visual-guide.html").read_text()


def test_visual_guide_contains_all_registered_graph_nodes() -> None:
    expected_nodes = {
        "decide_retrieval",
        "generate_direct",
        "retrieve",
        "is_relevant",
        "extract_sources",
        "generate_from_context",
        "grade_hallucination",
        "rewrite_query",
        "web_search",
        "no_docs_fallback",
    }

    for node in expected_nodes:
        assert f'id: "{node}"' in GUIDE


def test_visual_guide_contains_important_routes() -> None:
    expected_routes = {
        ('from: "decide_retrieval", to: "generate_direct"'),
        ('from: "decide_retrieval", to: "retrieve"'),
        ('from: "web_search", to: "is_relevant"'),
        ('from: "grade_hallucination", to: "rewrite_query"'),
        ('from: "is_relevant", to: "no_docs_fallback"'),
    }

    for route in expected_routes:
        assert route in GUIDE
