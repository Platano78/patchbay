# Memory

Patchbay keeps one local memory shared by the assistant's personas. It stores three kinds of entry:

- **How to talk to you:** standing preferences about tone and style.
- **About you:** lasting facts and preferences.
- **Right now:** temporary details about the present or a trip. Each has an end date and moves to History when it expires.

## How things get in

Say “remember that…” to save something right away. The assistant reads back the saved words so you can catch a transcription mistake. When the background pass finds a lasting fact, it suggests it and asks once at the end of a later reply whether to remember it. A short “yes” confirms it. Temporary facts and style preferences are saved directly and announced. If the same lasting suggestion comes up in a later conversation, it is confirmed automatically.

The background pass skips voice checks, device controls, and turns that change a voice or mode. Every extracted item must quote words from a user turn. It does not use assistant replies as evidence. A fact about the owner (not a rule for how to talk) also needs the owner speaking about themselves: a word like "I", "my" or "me", or a reply that agrees with the assistant. A name needs a naming phrase such as "my name is" or "call me". A complaint about an answer ("you gave me X, now you're giving me Y") is never read as a fact. The trade-off: a fact said without any first-person word ("coffee near the station") is not picked up; say it plainly or ask the assistant to remember it.

## Fixing memory

Use the Memory panel to edit, forget, restore, keep, or dismiss an entry. You can also say “forget…” or “undo that.” Changes are logged. Extracted suggestions cannot replace something saved by you or by the panel without your approval.

## Trade-offs

Asking interrupts, so the assistant asks at most once per conversation, and the history follows the fact, not the stored suggestion: a fact you ignore is offered at most twice in total, at least a week apart (`VOICE_MEMORY_OFFER_MAX`, `0` means never offer; `VOICE_MEMORY_REOFFER_S`), even when the suggestion expires after a week and the background pass finds it again. Once those offers are spent the pass does not suggest that fact again; saying “remember that…” still saves it. A suggestion you decline is not suggested again either. Both checks use the same similarity as the duplicate check (about 80% shared words), so in a long sentence a single changed word, such as a different name, counts as the same fact and is not suggested; short facts with a different object (“likes tea”, “likes coffee”) are separate. An offer that is waiting for your “yes” or “no” survives a restart. When a reply needs a tool first, the offer is carried on the request that produces the spoken answer and counted once. A mistaken temporary label can hide a lasting fact after a few days; it remains in History and can be restored. Including active facts in each prompt costs extra tokens. The background pass can miss a real fact spoken during a comedy mode, and speech recognition can still mishear a name.

Memory stays in the configured Patchbay store and is stripped from requests that go to a non-local brain or to a fallback that is not marked `"local": true`; a fallback marked local receives the complete request. Background extraction can race with a brain switch: set `VOICE_MEMORY_EXTRACT=off` (before starting the pipeline) if you switch between trusted and untrusted endpoints. It is an unencrypted SQLite file: keep its directory private (restrictive umask), because local storage alone is not access control, and treat every connected client as able to read and edit it through the Memory panel. It is meant for a compact picture of you, not a searchable history of past conversations.
