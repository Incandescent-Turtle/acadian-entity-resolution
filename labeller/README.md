# Pair labeller

Barebones local page for hand-labelling RQ2 candidate pairs (stdlib only, 127.0.0.1).

    uv run python labeller/serve.py --config configs/rq2_ollama.yaml [--port 8765]

Open http://127.0.0.1:8765/ . It reads `rq2.candidates_out`, writes `rq2.labels_path`
(`data/rq2/labelled_pairs.jsonl`) after every click, and resumes at the first unlabelled pair.

Keys: **m** match, **n** not a match, **u** unsure (each saves and goes to the next pair);
**←/→** previous/next. Tick "family decided it" and/or type a note *before* pressing the key
(keys are off while typing in the notes box; press Tab out, or click a button).
Going back shows the saved answer; labelling again overwrites it.
