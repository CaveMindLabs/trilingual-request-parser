# Working on this repository

- What it is and how it runs: `README.md`. Every choice: `settings.toml`.
- **This repository is meant to be public.** Nothing private goes in it: no names of clients or
  employers, no job applications, no tokens. Secrets live in `.env`, which git ignores.
- **Heavy files never go in git**: data, base model and weights live in `store/` (or where
  `.env` says) and on Hugging Face.
- The test part plays no role in any choice. Settings are chosen on the dev part only, and
  `evaluate ours` is run on the test part once a run is final.
- No figure is typed by hand: `python -m request_parser.report` writes the tables from
  `results/`.
- Simple English, no long dashes, acronyms explained at their first use.
- After a change to the code: `python -m unittest`, then `tests/smoke.sh` (every step with a
  tiny model, on the processor).
- Commits carry no co-author line.
