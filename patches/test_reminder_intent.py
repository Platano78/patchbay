"""turn_intents.parse_reminder: the reminder and list phrasings the server owns.

A small model skips tool calls and then says it acted (2026-12-03), so the core phrasings are
parsed here and executed by the server; the model only says the result.
"""
from __future__ import annotations

import pytest

from patches import memory_store, turn_intents
from patches.turn_intents import ReminderIntent as R


@pytest.mark.parametrize("text,expected", [
    ("remind me at 2 to call Dana", R("add", "call Dana", "at 2")),
    ("Remind me at 2 to call Dana.", R("add", "call Dana", "at 2")),
    ("remind me in 20 minutes to check the oven", R("add", "check the oven", "in 20 minutes")),
    ("remind me tomorrow morning to water the plants", R("add", "water the plants", "tomorrow morning")),
    ("remind me to call Dana at 2", R("add", "call Dana", "at 2")),
    ("remind me to check the oven in 20 minutes", R("add", "check the oven", "in 20 minutes")),
    ("hey, can you remind me to take out the trash tonight?", R("add", "take out the trash", "tonight")),
    ("please remind me on Friday at 9 to pay rent", R("add", "pay rent", "on Friday at 9")),
    ("set a reminder for 3 pm to stretch", R("add", "stretch", "3 pm")),
    ("set a reminder to stretch in an hour", R("add", "stretch", "in an hour")),
    ("remind me about the meeting tomorrow at 10", R("add", "the meeting", "tomorrow at 10")),
    ("remind me in half an hour that the laundry is done", R("add", "the laundry is done", "in half an hour")),
    ("remind me to call Dana", R("add", "call Dana", "")),
    ("what are my reminders", R("list")),
    ("What reminders do I have?", R("list")),
    ("do I have any reminders", R("list")),
    ("list my reminders", R("list")),
    ("cancel the oven reminder", R("cancel", "oven")),
    ("cancel my reminder to call Dana", R("cancel", "call Dana")),
    ("delete the reminder about the oven", R("cancel", "the oven")),
    ("remove my reminder", R("cancel", "")),
    ("add milk to my list", R("task_add", "milk")),
    ("Add milk and eggs to my shopping list.", R("task_add", "milk and eggs")),
    ("put bread on the list", R("task_add", "bread")),
    ("add batteries to the to do list", R("task_add", "batteries")),
    ("what's on my list", R("task_list")),
    ("What is on my shopping list?", R("task_list")),
    ("read my list", R("task_list")),
    ("read me the grocery list", R("task_list")),
    ("check off milk", R("task_done", "milk")),
    ("cross milk off my list", R("task_done", "milk")),
    ("check off the eggs from my list", R("task_done", "the eggs")),
    ("mark milk as done on my list", R("task_done", "milk")),
    ("take milk off my list", R("task_done", "milk")),
])
def test_positives(text, expected):
    assert turn_intents.parse_reminder(text) == expected


@pytest.mark.parametrize("text", [
    "remind me what we talked about",
    "remind me how to make pancakes",
    "what's on my calendar today",
    "add a meeting to my calendar",
    "show the list",          # the nearby follow-up keeps it
    "show me the list",
    "cancel my meeting",
    "cancel all my reminders",
    "remember that I take my coffee black",
    "ask Hermes to remind me to call Dana at 2",
    "Hermes, remind me to call Dana at 2",
    "what's the weather today",
    "the reminder was annoying",
    "I made a list of things",
    "mark the email as done",
    "",
])
def test_negatives(text):
    assert turn_intents.parse_reminder(text, agent_names=["Hermes"]) is None


def test_neighbouring_parsers_do_not_claim_reminder_phrasings():
    for text in ("remind me at 2 to call Dana", "what are my reminders", "add milk to my list",
                 "check off milk", "what's on my list"):
        assert turn_intents.parse_calendar(text) is None
        assert turn_intents.parse_weather(text) is None
        assert memory_store.parse_memory_intent(text) is None
    assert turn_intents.parse_followup("what's on my list") is None
