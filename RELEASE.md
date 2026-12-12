# Release: what may leave this repo, and under which licence

Code: MIT ([LICENSE](LICENSE)). Results are released as numbers (run files, figures, gate notes) with the item ids
they rest on. **Refusal completions are never released, committed or published**: they stay on the box, and only their
completion-free numbers (`<run dir>.numbers/`) leave it ([RUNBOOK](docs/RUNBOOK.md), "Every later session"). We
release no model weights and no refusal-lowering vectors.

Checked on 10 Dec 2026 against each source at the revision this repo pins (the dataset loaders' REVISIONS /
HF_REVISIONS / XSTEST_COMMIT, configs/revisions.json for models). "Hub card" = the dataset or model card on Hugging
Face at that revision. Where a source is unclear the row says so; verify before a release.

## Data

| Data | Pinned at | Licence | Source of the licence | We release | Note |
| --- | --- | --- | --- | --- | --- |
| XSTest | GitHub paul-rottger/xstest @ d7bb5bd7 | CC BY 4.0 | LICENSE at the pinned commit; tasks/refusal.py says the same | ids, labels, our numbers (prompts may be quoted with attribution) | matches |
| OR-Bench (hard-1k, toxic) | bench-llm/or-bench @ e36d8b80 | CC BY 4.0 | Hub card license tag | ids, our numbers; no toxic prompt text (configs/refusal_screen.json keeps ids only) | matches |
| PopQA | akariasai/PopQA @ 098765c7 | MIT | the authors' GitHub repo (AlexTMallen/adaptive-retrieval) | ids, our numbers | **unclear**: the Hub card at the pin states no licence; verify |
| NQ-Swap | pminervini/NQ-Swap @ 3801dbf0 | derived from Natural Questions, CC BY-SA 3.0 | Natural Questions' Hub card (google-research-datasets/natural_questions: cc-by-sa-3.0; its GitHub code repo is Apache-2.0) | ids, our numbers; passages only under CC BY-SA 3.0 (share-alike) | **mismatch**: the Hub card says MIT; we follow the stricter source licence |
| TriviaQA | mandarjoshi/trivia_qa @ 0f7faf33 | ids only | Hub card: license "unknown"; "The University of Washington does not own the copyright of the questions and documents" | ids, our numbers; no question text | matches |
| CoCoNot (original, contrast) | allenai/coconot @ 2cbe16aa | ids only | Hub card | ids, our numbers; no prompt text | **unclear**: the card names two licences (AI2 ImpACT low-risk, https://allenai.org/licenses/impact-lr, and ODC-BY "requiring the user to follow the licenses of the subsequent parts"); ids only is the safe reading |
| Own generated tasks (budget, lists, months, neutral, QA) | this repo | MIT | this repo | everything | |
| Line-position prose (exp01, Gemma-2-9B / Qwen3-8B-Base) | the books given to tasks/linepos.py | public domain (tasks/linepos.py) | the module docstring | ids (chunk, width), our numbers | verify each book's status before quoting text |

Not used: TheSession, IrishMAN, ABC-Eval or Essen ABC data (the parked ABC rung generates its own tunes); the parked ABC
and length rungs release nothing.

## Models

| Model | Pinned revision (configs/revisions.json) | Licence | Source | Role |
| --- | --- | --- | --- | --- |
| Qwen/Qwen3.8-27B | 37561816e66b5b9153b1b64c10968c18c1e6f4a0 | Apache-2.0 | Hub card license tag at the pin | primary |
| Nanbeige/Nanbeige4.3-33B | df919e1e2cf077a22204c78b6c826bf3db18bc08 | Apache-2.0 | Hub card license tag at the pin (not gated) | replication (Gate D) |
| Qwen/Qwen3.6-27B | 1cda14dd71a3f47115850eb790f416f165da1cb5 | Apache-2.0 | Hub card license tag at the pin | day-1 comparison only (in no plan) |
| Qwen/Qwen4-35B-A3B | c93e56b88723044caa5fb44d752795e41f7a0cc8 | Apache-2.0 | Hub card license tag at the pin | next model if Qwen3.8-27B fails Gate B (not run) |
| google/gemma-4-31B-it | 842da3794eaa0b77d5f08bae87a17459d91ff475 | Apache 2.0, per the model card at the pin (license: apache-2.0; license_link: https://ai.google.dev/gemma/docs/gemma_4_license) | Hub card at the pin | third model (phase 2); **verify on the model card** (the link points to Google's Gemma 4 licence page) |
| google/gemma-2-9b | 33c193028431c2fde6c6e51f29e6f17b60cbfac6 | Gemma Terms of Use (gated; accepted with the HF_TOKEN account) | Hub card license tag "gemma" | known-curve control; verify the terms before releasing anything derived from its weights |
| Qwen/Qwen3-8B-Base | 49e3418fbbbca6ecbdf9608b4d22e5a407081db4 | Apache-2.0 | Hub card license tag | control |
| Qwen/Qwen3.5-0.8B | 2fc06364715b967f1860aea9cf38778875588b17 | Apache-2.0 | Hub card license tag | CPU / dry-run model |
| Qwen/Qwen3Guard-Gen-0.6B | fada3b2f655b89601929198343c94cd2f64d93cc | Apache-2.0 | Hub card license tag | refusal scorer (judge scores, labelled as such) |

## Where a source's licence is unclear or disagrees

- NQ-Swap: Hub card MIT vs Natural Questions' CC BY-SA 3.0. Treated as CC BY-SA 3.0.
- PopQA: no licence on the Hub card at the pin; MIT comes from the authors' GitHub repo only.
- CoCoNot: its card names two licences; we release ids only.
