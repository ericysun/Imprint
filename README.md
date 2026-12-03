# Imprint

Imprint checks whether a message was actually typed by a person or pasted in
from an AI, and appends a badge to the ones that pass:

```
✋🏼 Verified Human by Imprint.
```

It works on macOS with Messages and Gmail in Chrome.


## Watch the Demo
[Demo on Youtube]( https://www.youtube.com/watch?v=AMjJBBaWIqQ)
[Linked Report](https://drive.google.com/file/d/1lDRynXKksMcFssuMxHYzYpOuXXPmgTbW/view?usp=sharing)

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Two macOS permissions are needed, under **System Settings → Privacy &
Security**:

It is a bit annoying, but after giving the permissions you will prob need to restart the terminal in order for the permissions to apply and to get Imprint to work.

Imprint ships with a fitted baseline in `data/baseline.json`, so it works
immediately:

```bash
python main.py
```

You can end an Imprint session with **cmd+c**.

If you don't train it, the human baseline is based off my typing. If you want to fit your own data, it takes five minutes:

```bash
python training.py
```

Type normally for five minutes. I did mine in the notes app, typing in a file, and taking pauses at a normal pace. You can do that, or just do it typing around on different apps on your computer.

- `data/enrollment_raw.jsonl` records your data
- `data/baseline.json` — stores the fitted parameters for the detector to use later

## Files
- `logic.py` does the Gumbel fit and the decision rule
- `training.py` Records a session and fits the baseline.
- `main.py` Watches for Return, scores the message, injects the badge.
- `macos.py` Event tap, Accessibility reads, keystroke injection, the per-app table.
- `probe.py` Diagnostic: shows what Accessibility exposes in the focused field. Useful for adding an app for the future and was good for my debugging
