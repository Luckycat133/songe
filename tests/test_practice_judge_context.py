import asyncio

from songe.practice.checks import changes


def test_change_judge_sees_middle_source_evidence_and_the_question(monkeypatch):
    from songe.practice import checks

    async def answers(*args):
        reply = {"content": "The excerpt does not give that date.", "tool_calls": [],
                 "finished": True, "reasoned": False}
        return reply, reply | {"content": "That date is not in the supplied notes."}

    monkeypatch.setattr(checks, "two_answers", answers)

    class Judge:
        async def ask(self, prompt, *args, **kwargs):
            assert "QUESTION_AT_END" in prompt
            assert "SOURCE_AT_START" in prompt
            assert "MIDDLE_SOURCE_EVIDENCE" in prompt
            return {"follows": "both"}

    row = {"messages": [{"role": "user", "content":
            "SOURCE_AT_START\n" + "Background material. " * 40 + "MIDDLE_SOURCE_EVIDENCE"
            + "Background material. " * 40 + "\nQUESTION_AT_END"}]}
    kept, why, _ = asyncio.run(changes(row, {"text": "Say when the notes do not say.",
                                           "lesson": "Admit missing source information."}, Judge()))
    assert not kept and why["changes"] == ["both", "both"]


def test_an_agent_scene_is_judged_without_its_harness_system_prompt(monkeypatch):
    # A real agent's system prompt runs 10-30k characters; it is not evidence
    # about the request and must not push the scene over the judge's limit.
    from songe.practice import checks

    async def answers(*args):
        plain = {"content": "Done.", "tool_calls": [], "finished": True, "reasoned": False}
        return plain, plain | {"content": "Done, and the tests pass."}

    monkeypatch.setattr(checks, "two_answers", answers)
    asked = []

    class Judge:
        async def ask(self, prompt, *args, **kwargs):
            asked.append(prompt)
            return {"follows": "B"}

    messages = [{"role": "system", "content": "HARNESS_RULES " + "Be careful. " * 3000},
                {"role": "user", "content": "Fix the rounding bug."}]
    row = {"messages": messages, "scene": {"right_steps": [{"tool": "none"}]}}
    kept, why, _ = asyncio.run(changes(row, {"text": "Say whether the tests pass.",
                                           "lesson": "Report test results."}, Judge(), agent=True))
    assert why["changes"] != "context too long to judge"
    assert asked and all("Fix the rounding bug." in p and "HARNESS_RULES" not in p for p in asked)
