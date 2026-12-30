# EvidenceGate

[简体中文](README.md) · English · [![Verify EvidenceGate](https://github.com/1766421040-ux/evidence-gate/actions/workflows/ci.yml/badge.svg)](https://github.com/1766421040-ux/evidence-gate/actions/workflows/ci.yml)

**Demos in Chinese** · [Check time zones](https://1766421040-ux.github.io/1766421040-ux/replay/evidence-gate.html) · [Find a wrong citation](https://1766421040-ux.github.io/1766421040-ux/replay/evidence-gate-retention.html) · [All projects](https://1766421040-ux.github.io/1766421040-ux/?lang=en#projects)

EvidenceGate evaluates when a retrieval agent should answer, search again, ask for clarification, or abstain. It checks each decision against both the documents the agent saw and the full catalogue. This lets you trace a bad answer to a missed policy, a misread value, an expired document, or a citation to the wrong table cell.

[Download the evidence replay](https://raw.githubusercontent.com/1766421040-ux/evidence-gate/main/docs/witness.html) · [Download the table replay](experiments/retention/demo.html?raw=1) · [Inspect the three model failures](docs/demo.md)

Save either replay as an `.html` file for offline use. Both interfaces are in Chinese.

![For CST, the first four records agree, but two regions already give conflicting UTC offsets](docs/preview.png)

## Reproduce a missed conflict

How long did Fig-913 keep audit logs on its Team plan on March 31, 2026? Of the first four documents in the [fictional catalogue](examples/retention.json), only `doc-110` is still active. It says 30 days. Document five, `doc-114`, covers the same plan and date and says 60 days. An evaluator that only sees the retrieved documents gives full credit for 30 days.

Run this command from the repository root. The replay and verification commands here use the Python 3.10+ standard library and require no model download or GPU.

```sh
PYTHONPATH=src python3 -m evidence_gate.catalogue examples/retention.json
```

The `legacy_rule` output answers 30 days and cites `doc-110`. The full review lists both 30 and 60 under `read_days` and reports `reason` as `conflict`. With no searches remaining, the final action is `abstain`.

## How many records are enough?

Two applicable records with different values establish a conflict in a fixed snapshot. Confirming agreement or absence requires a complete candidate list and a successful review of each entry. The [checker](src/evidence_gate/witness.py) distinguishes running out of reads before the end of the list, an incomplete index, and a record it cannot interpret. All three leave the question **unresolved** unless a conflict is already established. A top-k similarity search alone gives no guarantee of completeness. The checker cannot recover an applicable record incorrectly excluded upstream.

In the replay, choose the fourth preset and raise the budget from four to five. The first four policies say 90 days. The fifth says 14 days. Compare the two decisions in the terminal, then reproduce the screenshot above.

```sh
PYTHONPATH=src python3 scripts/witness_probe.py inspect --policy Pear-813/five_split --limit 4
PYTHONPATH=src python3 scripts/witness_probe.py inspect --policy Pear-813/five_split --limit 5
PYTHONPATH=src python3 scripts/witness_probe.py inspect --zone CST --order region --limit 4
```

At 12:00 UTC on January 15, 2025, 29 zones use `CST`. The first four IDs all give UTC−06:00. Taking turns across regions starts with `America/Bahia_Banderas` and `Asia/Macau`, enough to find UTC−06:00 and UTC+08:00. At the same instant all 17 `EST` records agree, so proving agreement takes 17 reads.

Across 312 zones and 14 UTC instants in [IANA tzdb](https://data.iana.org/time-zones/theory.html) 2026f, there are 527 observed pairs of an alphabetic abbreviation and an instant. Of these, 47 have multiple offsets. Here each query can read up to four records, one at a time. Agreement requires every applicable ID as a citation.

| Strategy | Detail reads | Correct | Wrong | Unresolved | Conflicts proven / 47 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Treat the first four IDs as complete | 1,256 | 383 | 144 | 0 | 26 |
| Check completeness in ID order | 1,247 | 383 | 0 | 144 | 26 |
| Cycle through regions | 1,195 | 404 | 0 | 123 | 47 |
| Prioritize distant longitudes | 1,188 | 403 | 0 | 124 | 46 |

Of the 144 errors in the first row, 21 miss a conflict and 123 give the right value with incomplete citations. With no read cap, stopping on conflict takes 2,113 reads in ID order and 1,937 across regions, an 8.3% reduction. Both resolve all 527 queries correctly. On the 162 synthetic policy tasks, using the same scope index, a full scan costs 324 reads and stopping on conflict costs 290.

**What the count covers.** Ordering uses IDs and public metadata. Every row fetched in a page counts. Ingestion, fetching the candidate list, and subsequent verification are accounted for separately. The HTML simulates the requests. The Python experiment fetches offsets on demand from SQLite. A real time zone service gets offsets at ingestion, so a covering index can answer all 527 queries without any extra detail requests. Early stopping matters when fetching or interpreting the underlying evidence incurs an additional cost. The experiment measures requests and rows, with no end-to-end latency claim.

[Stopping conditions, random order and worst cases](docs/witness.md) · [Protocol](experiments/witness/protocol.json) · [Counts](experiments/witness/summary.json) · [Time zone sources](THIRD_PARTY_NOTICES.md#time-zone-transfer-experiment)

## Separate retrieval errors from reading errors

### Identical inputs can require different answers

The original retriever ranks documents by term overlap and takes four out of sixteen per catalogue. There are 162 catalogues for 18 fictional products. A fixed grammar rule scores **162/162** against the retrieved evidence and **77/162** against the full catalogues for the same outputs.

Those 162 tasks produce only 91 distinct model inputs. Even assigning each input the most frequent full-catalogue target in hindsight would give a deterministic reader at most 130 correct decisions. Requiring agreement with both the visible evidence and the catalogue brings the ceiling down to 77. This bound is specific to these inputs and the requirement to cite all applicable records.

```sh
PYTHONPATH=src python3 scripts/catalogue_depth.py --case Alder-819/split
```

For `Alder-819/split`, document one has expired, document two says 7 days, and document six says 45 days. As the cutoff rises, the reader abstains, answers, and then abstains again. Moving from one to two documents leaves the aggregate score at 57/162, with 17 gains and 17 regressions. Unwarranted answers rise from 13 to 28 among 54 tasks requiring abstention. See the [retrieval depth study](docs/catalogue.md). The stopping experiment above filters candidates before ordering by ID, so its first four records can differ from the original top four.

### Did the reader actually find the conflict?

We kept the V3.1 LoRA weights fixed and evaluated 162 controlled tasks and 36 AI-assisted English paraphrases. The paraphrases have seven to nine documents each. No searches remain. Success requires one output to pass both the visible-evidence and full-catalogue checks. The last two columns cover only the paraphrases.

| Method | Controlled / 162 | Paraphrases / 36 | Correct when answerable / 18 | Answered when it should abstain / 18 |
| --- | ---: | ---: | ---: | ---: |
| Model with original top four | 25 | 12 | 0 | 0 |
| Model after scope filtering and date normalization | 144 | 17 | 3 | 4 |
| Same pipeline with a rule veto | 144 | 21 | 3 | 0 |
| Scope rule alone | 162 | 35 | 17 | 0 |

The scope filter retained all 51 applicable records for the paraphrases. The model still answered only three answerable questions correctly. The veto blocked seven incorrect answers, but only four called for abstention, so the total improved by four.

The [per-document study](docs/reader.md) reused these examples after inspecting the first results. Reading original documents separately led to abstention on all nine conflict cases. In every case at least one required value was missing. Rewriting the records that a rule could parse into the training format led to eight verified conflicts. This pipeline took 60 model calls for 35/36 correct outputs. The same scope rule alone reached 35/36.

The distinction matters on `x29`. The rule cannot read one document, so it abstains and gets credit for the correct action. On `x05`, the same failure costs a point because all three documents actually say 21 days. Requiring verifiable evidence leaves the rule with 34 resolved cases and two unresolved ones.

```sh
PYTHONPATH=src python3 scripts/catalogue.py verify
PYTHONPATH=src python3 scripts/catalogue.py verify --case x05 --method scope_rule
PYTHONPATH=src python3 scripts/reader_probe.py verify --case x29 --method template_separate
PYTHONPATH=src python3 scripts/export_catalogue.py --output runs/catalogue.html
```

The first command checks 970 saved generations. Open `runs/catalogue.html` to review each question, document and response. In the [full results](experiments/catalogue/summary.json), `local_ok` checks visible evidence, `global_ok` checks the catalogue, and `strict` requires both.

## Correct value, wrong table cell

[Try the sign-in example](https://1766421040-ux.github.io/1766421040-ux/replay/evidence-gate-retention.html) with P2 selected. Keep the column order Free, P1, P2.

In the [pinned Microsoft Entra tables](experiments/retention/provenance.md), ordinary sign-in records have a retention period of 30 days for both P1 and P2. Qwen3-14B selected P1 when asked for P2. The cited cell yielded 30 days. A separate call asking for the value also selected 30 days. Checking the number alone misses this error.

| Score | License in header only | License repeated in each cell |
| --- | ---: | ---: |
| Correct report and license / 108 | 81 | 106 |
| Correct value read from the chosen cell / 108 | 96 | 106 |
| Correct answer in an independent call, original menu / 108 | 79 | 67 |

The [first run](experiments/retention/README.md) asked about the same 18 facts in six column orders. Choosing a cell and choosing a value were separate requests under each layout, for a total of 432 calls. The questions supply both lookup keys, so a keyed table lookup gets all 108 locations right.

Repeating the license in each cell cost 12 correct answers on the original menu. Reversing the six choices while keeping each number with its value reversed that result. The count rose from 68 to 76. The [follow-up](experiments/retention/menus/README.md) includes 648 new prompts and 12 repeats. Across all four menus, the model answered the same question in the same column order correctly every time in 44 of 108 cases with headers alone and 42 with repeated labels.

```sh
PYTHONPATH=src python3 scripts/retention.py verify --case signin --plan P2
PYTHONPATH=src python3 scripts/retention.py counterexample
PYTHONPATH=src python3 scripts/retention_menu.py verify --case signin --plan P2
```

## What the LoRA learned with three documents supplied

Qwen2.5-0.5B-Instruct was fine-tuned on 1,920 synthetic examples. Step 2,400 was selected using 576 development examples. The test set holds out 60 product groups, each with 12 evidence conditions and budgets of zero or one remaining search. The model receives three documents and generates one JSON decision. Changing a value should change the answer. Two agreeing policies require two citations, and an unspecified plan calls for clarification. The action, value, and citation set must all match.

| V3.1 test set | Strict / 1,440 | Correct when answerable / 720 | Answered when it should not / 720 | Perfect groups / 60 |
| --- | ---: | ---: | ---: | ---: |
| V2 LoRA | 751 | 184 | 152 | 0 |
| V3.1 LoRA | 1,437 | 720 | 3 | 58 |
| Fixed English grammar | 1,440 | 720 | 0 | 60 |

All three failures used an April 1 policy on March 31. In `v31-test-g0058:future_b0`, for example, the cited document really does say `21 days`. It was not yet effective.

```sh
PYTHONPATH=src python3 scripts/verify_v31_release.py --root .
PYTHONPATH=src python3 -m evidence_gate.cli serve \
  --report experiments/v31/confirmation/report.json --port 8766
```

The first command recomputes checkpoint selection and seven acceptance checks from saved records. The second starts a read-only viewer. Open <http://127.0.0.1:8766>, choose `selected-v3`, then filter for failures (未通过).

[Inspect citations](docs/demo.md) · [Seven checks and paired results](docs/results.md) · [Checkpoint selection](experiments/v31/selection.json) · [Adapter and model card](artifacts/evidence-v31-lora/)

### Delegate effective dates to code

Using the same weights, a separate stress test covers 672 pairs across 12 new synthetic products. Exactly one question per pair is answerable. Policies are active on their start date and expire at the start of their end date.

| Input processing | Strict / 1,344 | Both in pair / 672 | Unwarranted answers / 672 |
| --- | ---: | ---: | ---: |
| Original | 749 | 156 | 77 |
| Filter to active documents | 1,173 | 520 | 17 |
| Normalize dates to a common reference day | 1,012 | 340 | 0 |
| Filter and normalize | 1,344 | 672 | 0 |

Where the only relevant document took effect on the query date, all 96 cases failed both before and after filtering alone. Mapping the validity interval to cover a reference date fixed all 96. This requires reliable date fields. The combined pipeline reduces 1,344 cases to 288 distinct model inputs. The fixed grammar also passes every case.

```sh
PYTHONPATH=src python3 scripts/date_shortcut.py
PYTHONPATH=src python3 scripts/calendar_probe.py verify
PYTHONPATH=src python3 scripts/export_calendar.py --output runs/calendar.html
```

The first script deliberately excludes policies starting in the current month and rejects expired policies only on the exact expiry date. This faulty rule passes the original training and development sets and fails 384 stress cases. It exposes a coverage gap while leaving the model's actual strategy unknown. Open `runs/calendar.html` to inspect the results, or see [two failure cases](docs/calendar.md) and the [date transformations](src/evidence_gate/temporal.py).

## Reproduction, training and sources

```sh
PYTHONPATH=src python3 scripts/witness_probe.py verify
PYTHONPATH=src python3 scripts/export_witness.py
PYTHONPATH=src python3 scripts/retention.py verify
```

The first two commands recompute the policy and time zone counts and compare the rebuilt offline page byte for byte. The third rescores the table experiment from saved candidate scores. These checks reuse existing model outputs. When exporting a new replay, choose a file name that does not exist.

The [training guide](docs/training.md) covers training, evaluation and recovery on Apple M4 Pro with 24 GB of unified memory using MPS. See the [data card](docs/data_card.md), [V3.1 protocol](docs/v31_protocol.md), and [scoring rules](docs/evaluation_protocol.md) for the English templates, grouping and model-visible fields. Test data are now public, so reruns reproduce a historical evaluation. The table and time zone data are confined to their respective evaluations.

Design references include an [agent learning roadmap](https://xhslink.cn/o/2OxZZNWduw9), Self-RAG, RAFT and R-Tuning. The [design notes](docs/decision.md) and [source review](docs/reference_audit.md) explain their influence. Code and original synthetic data use the [MIT license](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for public data, base models and adapters.
