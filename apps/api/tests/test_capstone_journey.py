"""Phase 16 acceptance test: the whole Helio journey through every module, end to end.

Runs `cognivex demo` in its quick mode against its own throwaway database and model folder
(independent of the session-scoped test app), then checks the steps that carry the story.
"""

import pytest

from cognivex_api import demo


@pytest.fixture(scope="module")
def steps(tmp_path_factory: pytest.TempPathFactory) -> dict[str, demo.Step]:
    out = tmp_path_factory.mktemp("capstone") / "journey.md"
    code = demo.main(quick=True, out=str(out))
    text = out.read_text(encoding="utf-8")
    assert code == 0, text  # every step returned the status it should
    return {s.title: s for s in demo.LAST_RUN}


def test_every_module_is_exercised(steps: dict[str, demo.Step]) -> None:
    chapters = {s.chapter.split(" ", 1)[1] for s in steps.values()}
    assert len(chapters) == 14 and len(steps) >= 50
    assert all(s.ok for s in steps.values())


def test_security_story_holds_end_to_end(steps: dict[str, demo.Step]) -> None:
    assert steps["No API key is rejected"].status == 401
    assert steps["Viewer cannot train models (RBAC)"].status == 403
    assert steps["Other tenant cannot read Helio's run"].status == 404
    assert (
        "blocked sources: []"
        not in steps["Indirect injection is dropped before the model"].highlight
    )
    assert "['blocked_injection']" in steps["Injected goal gets no side effects"].highlight
    assert "valid=True" in steps["Audit chain verifies"].highlight


def test_models_learn_something(steps: dict[str, demo.Step]) -> None:
    assert "read 'HEL-0731'" in steps["OCR a part label"].highlight
    assert "heard 'yes next stop'" in steps["Speech to text (round trip)"].highlight
    assert "verdict=defect" in steps["Inspect a dented part"].highlight
    assert "verdict=ok" in steps["Inspect a good part"].highlight


def test_operations_story(steps: dict[str, demo.Step]) -> None:
    assert "status=awaiting_approval" in steps["Agent run that needs a side effect"].highlight
    assert steps["Requester cannot approve their own run"].status == 403
    assert "('churn', 'production')" in steps["Model registry"].highlight
    assert "-> ok" in steps["Drift at the training date (expect stable)"].highlight
    assert "-> retrain" in steps["Drift today: the 2025 demo data has gone stale"].highlight
    assert "outputs match PyTorch: True" in steps["Export vision model to ONNX"].highlight
