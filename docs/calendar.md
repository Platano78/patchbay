# Calendar (read-only)

Ask "what's on my calendar today", "what do I have tomorrow" or "when's my next
meeting" and the assistant reads your agenda aloud. It only reads: it cannot add,
move or cancel anything, and it never speaks a location or description, only
titles and times.

## Set up

1. In your calendar app, find the **secret address in iCal format** (an `.ics`
   link) for each calendar you want. It looks like
   `https://calendar.example/ical/<long-secret>/basic.ics`.
2. Put the links in a file, one per line. A label is optional:

   ```
   Work | https://calendar.example/ical/<long-secret>/basic.ics
   https://calendar.example/ical/<another-secret>/basic.ics
   ```

3. Create the directory and file first (`mkdir -p ~/.config/patchbay`), then lock the
   file down. It is refused if anyone but you can read it:

   ```bash
   chmod 600 ~/.config/patchbay/calendar-urls
   ```

4. Point the server at it and set your time zone (default `America/New_York`). The
   pipeline reads its process environment, so for a foreground run export them before
   starting it; for a service, put them in the unit's environment instead:

   ```bash
   export VOICE_CALENDAR_ICS_FILE="$HOME/.config/patchbay/calendar-urls"
   export VOICE_CALENDAR_TZ=Europe/Berlin
   ```

5. `setup.sh` installs the two libraries (`icalendar`, `recurring-ical-events`).
   In an existing install: `<venv>/bin/pip install icalendar recurring-ical-events`.
   Restart the pipeline. If either library is missing the tool stays off.

## How it works, and the trade-offs

- **The link is a password.** Anyone with it can read the whole calendar. It is
  never logged, never put in an error message and never spoken. If it leaks,
  regenerate it in your calendar app.
- **Fresh enough, not live.** A successful fetch is reused for 5 minutes
  (4 s timeout, 5 MB limit, conditional requests); a first fetch that fails with no
  saved copy is retried once immediately. Changes you just made may take
  a few minutes to show.
- **Works through outages.** The last good copy is saved under
  `~/.cache/patchbay/calendar/` (private to you). If the feed can't be reached,
  that copy is used for up to 24 hours, and the answer starts "As of 2 hours ago:"
  once it is over an hour old. After 24 hours it says it can't reach the calendar.
- **Several calendars merge** into one sorted list. If one is unreachable, the
  answer says so.
- **Recurring events** (weekly, with skipped or moved occurrences) and daylight
  saving changes are handled: 9 AM stays 9 AM on your clock. Cancelled events are
  left out. Events without a zone are read in `VOICE_CALENDAR_TZ`.
- **Long days** list the first six things, then "and 2 more."
- **Local brains only.** Event titles go only to a brain marked `"local": true` in
  `brains.json`. A cloud brain gets "Calendar stays on local brains." unless you set
  `VOICE_CALENDAR_CLOUD=on`. If a request fails over to a fallback brain, the
  fallback sees the same calendar note. The check runs on fresh lookups: a cached answer can survive a brain switch and be reused on the new endpoint if the same words are repeated at the same turn number, so restart the pipeline before switching to an untrusted provider. The fallback sees the same note; use a trusted fallback or set
  `VOICE_FALLBACK_BRAIN=off`.
- **Titles are data.** Event titles are cleaned of links and formatting, cut to 60
  characters, and passed to the model as data, not instructions.
