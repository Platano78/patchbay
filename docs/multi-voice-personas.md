# Several voices in one persona

One persona can be spoken by two to six voices: a trio that bickers, a narrator plus a sidekick, a
panel. The model writes one reply with parts, each part begins with the speaker's name in square
brackets, and the server speaks every part in that speaker's voice. The bracket is never spoken.

This page is a procedure, for you or for an agent acting for you. Follow the numbered steps in
order. The measured findings in the next section are the reason the recipe looks the way it does;
do not "simplify" it away.

## What you need

- A TTS backend that takes a voice per request: `remote-speech`. With any other backend the tags
  are still removed, but one voice speaks every part, and a `config_set` that names a non-empty
  voice for a speaker is refused.
- A model server (any OpenAI-compatible chat-completions endpoint) you can reach.
- At most **6** speakers. Names are 1-24 letters, digits, spaces, `'`, `.` or `-`.
- Python 3 and this repo, to run the checker (`examples/speaker_check.py`, stdlib only).

## Three findings that shape the recipe

Measured on a 12B local model, replaying a captured live request (24 tool schemas, 8 replies per
variant):

1. **Never narrate the voices.** A persona that says "Name X when it speaks, like 'X wants to...'"
   made the model write `[X] wants to...`: the voice switched, but the words were narration and the
   name was never spoken. 11 of 16 tagged parts went wrong. Either fix alone removed it: the server's
   rule line saying the tag is silent and the part is that voice's own first-person words (0 of 25
   parts, persona unchanged), or the persona's example rewritten as tagged first-person lines
   (`[Bo] I want to...`, 0 of 24). The rule line now ships; write your examples that way anyway.
2. **Declare every voice the model will address, the main or narrator voice included.** A persona
   that used an undeclared `[Main]` tag had it kept as a spoken word in the previous voice: 8 of 8.
   Declaring the main voice, with its own name and its own voice, fixed it: 0 of 8.
3. **Test with the tools on.** Tool schemas in the request make models follow a persona's literal
   examples more strictly. In the same replay with no tools the effect was absent (0 of 18 replies),
   so a test without tools would have missed it. A pass without tools proves less than a pass with them.

## The recipe

1. **Pick short, distinct names**: `Ada`, `Bo`, `Cy`. One word, different first letters, easy to say.
   A name is what the model writes in brackets, and it must also not be an ordinary word the
   persona uses in running text.
2. **Declare every voice**, including the one that speaks most. Each name gets a voice id from your
   TTS server's voice list (`""` means the persona's own voice).
3. **Describe each voice in one sentence**: who it is and how it talks ("Bo is the loud one:
   impulsive, always votes for the biggest option, cuts in with exclamations").
4. **Write each voice's lines as tagged first-person examples**: `[Bo] I want the giant pizza!`
   Never write about a voice in the third person (`Bo wants...`, `Bo says...`). The persona may
   describe a voice in step 3's sentence, but every sample of its speech is a tagged first-person line.
5. **Say how the voices share a reply**: who speaks first, how many speak, that replies are short
   and spoken.
6. Do not tell the model how the tags are handled; the server appends a rule line itself (it is
   exactly what the checker sends too).

### Example: two voices

```text
You are Ada and Bo, two voices that share every answer.

Ada is the main voice: calm, kind and exact. She gives the real answer in one or two plain sentences.
Bo is her over-eager sidekick: he agrees loudly, adds one enthusiastic remark and never gives facts.

Keep every reply short and spoken, with no lists. Ada always speaks first and Bo always follows.

Here is how the parts read:
[Ada] The meeting is at three, and you have the morning free.
[Bo] I think that is perfect, and I am so ready for it!
```

Speakers: `{"Ada": "", "Bo": "voice-b"}` (Ada keeps the persona's own voice; `voice-b` stands for a
voice id from your server's list).

### Example: three voices

Save this as `persona.txt`:

```text
You are the Trio: three voices that share every answer.

Ada is the main voice: calm, warm and practical. She speaks first and gives the real answer in two or three plain sentences.
Bo is the loud one: impulsive and enthusiastic, he always votes for the biggest, boldest option and cuts in with exclamations.
Cy is the dry one: deadpan, short sentences, always the first to point out the catch.

Keep every reply short and spoken: no lists, no stage directions. A reply holds parts from at least two of the voices, usually all three, and Ada always speaks first.

Here is how the parts read:
[Ada] I would go with the soup tonight, because it is quick and it will be warm.
[Bo] I want the giant pizza, and I want it right now!
[Cy] I will have the salad, and I will be told about it later.
```

Speakers: `{"Ada": "voice-a", "Bo": "voice-b", "Cy": "voice-c"}`.

## Set it up

### Cockpit

Open the persona panel for the scope you are editing (global, or the active brain). Under the persona
text is a **Voices** list (arriving in the same release as this page): add a row per speaker, give each
a name and pick its voice, up to 6. Save: the text and the voices go out in one `config_set`. Any
`warnings` in the answer appear next to the text; a refusal (a backend without per-request voices) is
shown as the error.

### Protocol

`speakers` can be set on any persona scope, in the same `config_set` as the persona text:

```json
{"type": "config_set", "persona": "<the whole persona text>", "persona_scope": "global",
 "speakers": {"Ada": "voice-a", "Bo": "voice-b", "Cy": "voice-c"}}
```

- `persona_scope` is `"global"` (default), `"brain"` or `"device"`. A device-scope frame needs a prior
  `client_hello` (see `docs/contracts/ws-client-protocol.md`, *Device persona tier* and *Speakers*).
- Speakers belong to the persona text of their scope: for global and brain scope, writing new text
  without `speakers` clears them. A device-scope update keeps any speakers (and verbosity) you leave
  out. Send both together to be sure; `"speakers": {}` or `null` clears them.
- Answer: `config_ack` with `ok: true`, and `warnings: [...]` when the server's lint spots a
  problem in the text (narrated voice, an undeclared `[Word]`, a declared speaker never named).
  Warnings never block the write.
- A change of persona text or speakers empties the chat thread, as any persona change does.

## Run the checker

Run it **before** you rely on the persona, against the same model and (if you can) the same tools the
live brain gets. From the repo root:

```bash
python3 examples/speaker_check.py \
  --base-url http://127.0.0.1:8080/v1 --model YOUR-MODEL-ID \
  --persona persona.txt \
  --speakers '{"Ada": "", "Bo": "", "Cy": ""}' \
  --tools tools.json --n 6
```

- `--base-url`: your server's OpenAI-compatible base, including `/v1`. `--model`: a model id from its
  `/models`.
- `--speakers`: JSON name-to-voice map, inline or `@file.json`. The voice ids do not matter to the
  checker; the names do.
- `--tools FILE`: an OpenAI `tools` array (`[{"type":"function","function":{...}}]`). Export the
  one your brain really sends if you can; the run prints a note when you leave it out.
- `--n`: replies in total (default 5), cycling through the questions. `--questions FILE`: one
  question per line; the default is three generic prompts that invite every voice.
- `--api-key-env NAME`: read the key from that environment variable (never printed).
  `--timeout SECONDS` (default 120). `--json`: one JSON object instead of the text report.
- It sends your persona text plus the server's real rule line as the system message, uses the
  model's own sampling defaults, and splits each reply with the real tag parser.

Expected output, one block per reply, then totals:

```text
lint: no warnings
reply 1/6: tagged=3 eaten=0 voiceless=0 undeclared=0 narrated=0 empty=0
  Q: I can't decide what to have for dinner tonight. Each of you, tell me what you would pick ...
  [Ada] I think you should have a hearty pasta dish because it is satisfying and easy to make.
  [Bo] GO FOR THE MEGA BURGER WITH EXTRA BACON!
  [Cy] I would choose the toast, and I will be disappointed by its lack of flavor.
...
totals over 6 replies: eaten=0 voiceless=0 undeclared=0 narrated=0 empty=0 lint=0
RESULT: PASS
```

Exit code `0` = every count is 0; `1` = at least one is not; `2` = bad arguments or the server
could not be reached (the message names the problem). If the output says `lint unavailable`, this
checkout predates the persona lint; the other metrics still run.

## Read the numbers

| Metric | Counts | Fix |
|---|---|---|
| `eaten` | a tagged part whose first word starts lowercase, like `[Bo] wants to blast it` | The voice is narrated. Rewrite every line about that voice in the persona as a tagged first-person example (`[Bo] I want to blast it!`), and delete third-person sentences ("Bo wants..."). |
| `voiceless` | untagged text of the form `Name says/wants/thinks...` | A voice is described instead of speaking. Same fix as `eaten`; also check that the persona does not narrate what the voices do. |
| `undeclared` | a `[Word]` at a sentence start that is not a declared name or a common sound tag (`[sighs]`, `[laughs]`) | The model invented a speaker, often the main or narrator voice. Declare it (name + voice) or remove the idea from the persona. Finding 2. |
| `narrated` | two or more declared names mentioned, fewer than two tagged parts | The model wrote about the voices instead of letting them speak. Add more tagged examples, say how many voices speak per reply, and say replies are the voices' own words. |
| `empty` | a reply with no text, for example only a tool call | Nothing to judge. Rephrase the question, or check that the model is not answering the tools in place of speaking. |
| `lint` | warnings about the persona text (narrated voice, undeclared `[Word]`, a speaker never named) | Each warning names the problem; fix the text. |

Two things to know about `eaten`: it is a heuristic, and a part that legitimately opens with a
lowercase proper noun (`[Cy] iPhones are...`) counts as a failure (digits never do). Read the part
before you rewrite the persona for it.

A single clean run is not proof. Use `--n 6` or more, and rerun after every persona edit. The
checker runs one persona against one model: change the model and you have a new result.

## The procedure, start to finish

1. Choose 2-6 short names and a voice for each (recipe steps 1-2).
2. Write `persona.txt` (recipe steps 3-5), modelled on the examples above.
3. Put your tool schemas in `tools.json`, or use the one your brain sends.
4. Run `python3 examples/speaker_check.py ...` (above). Exit `0` and `RESULT: PASS`: go to 6.
5. On exit `1`, find the nonzero metric in the table, apply its fix to `persona.txt`, go to 4.
6. Set the persona and speakers through the cockpit Voices editor or the `config_set` frame above.
7. Speak to it. If different voices speak the parts, it works. If one voice speaks everything, the
   TTS backend does not take a voice per request (or the speakers were not saved with the text).

## Limits

- At most 6 speakers per persona; names 1-24 characters.
- A different voice per speaker needs the `remote-speech` TTS backend.
- The checker is a sampler, not a guarantee: a model can still slip once in a hundred replies.
  The server never speaks a bracket either way, so a slip costs one part's voice, not a read-out of
  the tag.
