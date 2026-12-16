# Circle to rocket trials

## Unassisted desktop run

Use this for end-to-end comparisons. Start with a blank whiteboard, issue
“draw one circle” and then “turn it into a rocket”. The two tasks use the
normal Rust agent and the same tool set. No reference, preset coordinates,
mock responses or initial clicks are supplied. Check the blank, circle and
rocket screenshots independently of what the model reports.

```sh
experiments/rocket/unassisted.sh inkling.toml artifacts/inkling-native
```

## Assisted diagnostics only

Do not include the following results in an unassisted ranking.

This isolates a single drawing task. The assisted trials start with a circle at
(800, 540) with a radius of 100 pixels on a 1600 by 1000 desktop. The
reference is the previous GPT-6.2-Sol low-effort drawing in Excalidraw.
Each model gets a text trial and a trial with the same reference PNG.

* **Plan** requests all additional polylines in a single response. No desktop
  tools or screenshots of the current canvas are involved. The test renders
  the returned points directly and saves the unmodified JSON.
* **Replay** starts Chrome in a disposable profile and sends the same points
  through the Rust agent's stroke tool. A local test double selects the pen,
  supplies one stroke per action and ends the run. Its end marker is scripted,
  so the saved screenshot and trace are the evidence of execution.
* **Agent** starts another fresh canvas and gives the model the normal
  OpenDive tool set. The agent chooses its own tools, plans each step from
  the current screenshot and reviews the outcome. The reference, when used,
  precedes the current screenshot for planning and review. Only initial
  circle creation is scripted.

Run from the repo root with a release build, Python 3.11+, Pillow, Chrome,
Xvfb, network access to Excalidraw and the configured router. Selecting a different
model switches the shared router. Send a Pi request
afterward to restore the previous model. Pi uses off. Inkling uses none, which can still produce reasoning tokens.

```sh
cargo build --release --locked
for model in pi inkling; do
  xvfb-run -a -s '-screen 0 1600x1000x24' python3 experiments/rocket/trial.py "$model" artifacts/rocket
done
python3 experiments/rocket/measure.py artifacts/rocket
```

The measurement rows give trial name, percent of planned ink near replayed
ink, then the reverse percentage. The tolerance is five pixels on the
864 by 540 previews. The measurement excludes the toolbar, side panel,
edges and original circle outline. A high score means the pointer reproduced
the plan in that region. It says nothing about whether the plan resembles
a rocket. Assess that separately by comparing the drawings to the example.

This is a single sample per condition. The plan and agent use different
prompts and output formats. Only comparing a plan to its own replay holds
all coordinates fixed. The results cannot establish a model's internal
representation or rank general desktop performance.

## Open-ended Sol trial

Pass one prompt per process to ensure each drawing gets a fresh canvas.
The prompts below contain no drawing hints. They are typed CLI tasks, so the
timing excludes speech. Sol uses the Codex profile with low reasoning.

```sh
for subject in house car plane village city; do
  experiments/rocket/unassisted.sh codex-sol.toml "artifacts/general/$subject" "draw a $subject"
done
```

Evaluate the image separately from the final reply. Check recognizability,
proportions, internal detail, connected outlines and variety across repeated
objects. The original rocket task starts with an existing circle, whereas
these five tasks start empty. A single run per prompt cannot distinguish
differences in training data from prompt effects or ordinary variation.
