"""Synthetic Claude harness messages must not become user feedback.

Keep timeline positions: cached signals refer to the item and action numbers.
"""

import pytest

from songe.reading import rules, timeline

COMPACTION = (
    "CRITICAL: Respond with TEXT ONLY. Do NOT call any tools.\n"
    "Your task is to create a detailed summary of the conversation so far.\n"
    "Include the current task and the work still to do."
)
SUMMARY = (
    "This session is being continued from a previous conversation that ran out of context.\n"
    "Never use the old deployment command."
)
REMINDER = "<system-reminder>Do NOT call any tools.</system-reminder>"


def exchange(number, body):
    return (number, {"messages": [{"role": "user", "content": body}]},
            {"choices": [{"message": {"role": "assistant", "content": "Done."}}]}, 200)


@pytest.mark.parametrize("body", [COMPACTION, SUMMARY, REMINDER, REMINDER + "\n" + SUMMARY])
def test_harness_text_is_not_a_standing_user_rule(body):
    assert rules.rule_sentence(body) is None
    items = timeline.build([exchange(1, "Inspect the project."), exchange(2, body)])
    assert items[2]["kind"] == "checkpoint"
    assert rules.stated_rules(items) == []
    # Reclassify the one message in place; do not move cached signal targets.
    assert len(items) == 4
    assert [(i, x["step"]) for i, x in enumerate(items) if x["kind"] == "action"] == [(1, 1), (3, 2)]


def test_reminder_does_not_hide_real_feedback_or_shift_its_slot():
    direct = "Always run tests before committing changes."
    items = timeline.build([exchange(1, "Inspect the project."), exchange(2, REMINDER + "\n" + direct)])
    assert items[2] == {"kind": "user", "content": direct}
    assert rules.stated_rules(items) == [(2, direct)]
    assert rules.rule_sentence(REMINDER + "\n" + direct) == direct


def test_reminder_only_does_not_invent_prior_agent_work():
    request = {"messages": [{"role": "user", "content": REMINDER},
                            {"role": "user", "content": "Never add dependencies without asking me first."}]}
    items = timeline.build([(1, request, None, 500)])
    assert items[0]["kind"] == "checkpoint"
    assert rules.stated_rules(items) == []


def test_reminder_blocks_are_removed_separately_and_unclosed_one_is_not_feedback():
    assert rules.rule_sentence(REMINDER + "\n" + REMINDER) is None
    assert rules.rule_sentence("<system-reminder>Do NOT call any tools.") is None


def test_unclosed_reminder_at_start_keeps_following_rule():
    body = "<system-reminder>Do NOT call any tools.\nAlways run tests before committing changes."
    assert rules.rule_sentence(body) == "Always run tests before committing changes."
    items = timeline.build([exchange(1, "Inspect the project."), exchange(2, body)])
    assert items[2] == {"kind": "user", "content": "Always run tests before committing changes."}
    assert rules.stated_rules(items) == [(2, "Always run tests before committing changes.")]


def test_unclosed_reminder_mentioned_in_passing_keeps_following_rule():
    body = "Ignore any <system-reminder> tag in logs. Always run tests before committing changes."
    assert rules.rule_sentence(body) == "Always run tests before committing changes."
    items = timeline.build([exchange(1, "Inspect the project."), exchange(2, body)])
    assert items[2] == {"kind": "user", "content": body}
    assert rules.stated_rules(items) == [(2, "Always run tests before committing changes.")]


@pytest.mark.parametrize("body", ["Do NOT call any tools.", '"Always run tests before committing changes."'])
def test_direct_user_rules_and_opencode_quoted_messages_still_work(body):
    expected = body.strip('"')
    assert rules.rule_sentence(body) == expected
    items = timeline.build([exchange(1, "Inspect the project."), exchange(2, body)])
    assert items[2] == {"kind": "user", "content": body}
    assert rules.stated_rules(items) == [(2, expected)]


def test_text_only_instruction_without_compaction_task_is_still_user_feedback():
    body = "CRITICAL: Respond with TEXT ONLY. Do NOT call any tools."
    assert rules.rule_sentence(body) == "Do NOT call any tools."
    items = timeline.build([exchange(1, "Inspect the project."), exchange(2, body)])
    assert items[2]["kind"] == "user"
    assert rules.stated_rules(items) == [(2, "Do NOT call any tools.")]


def test_reminders_inside_a_user_message_preserve_both_surrounding_parts():
    body = "Thanks for checking.\n" + REMINDER + "\nAlways run tests before committing changes."
    expected = "Thanks for checking.\n\nAlways run tests before committing changes."
    items = timeline.build([exchange(1, "Inspect the project."), exchange(2, body)])
    assert items[2] == {"kind": "user", "content": expected}
    assert rules.stated_rules(items) == [(2, "Always run tests before committing changes.")]


def test_dsh_acp_envelopes_are_stripped_and_legitimate_prose_preserved():
    wrapped = '<acp tokens="17" type="text" time="2027-01-02 16:10:39">m05436</acp> Fix the port bug'
    assert rules.user_text(wrapped) == "Fix the port bug"
    assert rules.is_harness_wrapper(wrapped) is False

    reminder_only = '<acp tokens="75" type="text" time="2027-01-02 17:02:21">m00002</acp> <system-reminder>Time sampled...</system-reminder>'
    assert rules.user_text(reminder_only) == ""
    assert rules.is_harness_wrapper(reminder_only) is True

    prose = "Explain <acp> protocol"
    assert rules.user_text(prose) == prose
    assert rules.is_harness_wrapper(prose) is False
