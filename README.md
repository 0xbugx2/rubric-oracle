# RubricOracle — a reusable semantic scoring primitive for GenLayer

**One-line:** register an immutable, weighted, multi-criterion rubric once;
anyone can then get a validator-consensus score of an artifact against
exactly that standard, with every stored decision field reproduced exactly
by the whole committee.

## Why this primitive exists

Grants, bounties, DAO proposal gates, content programmes and milestone
payouts all need the same sub-decision: *does this artifact meet this
published standard, and by how much?* Today each contract re-implements it
as an ad-hoc "ask an LLM for a score" prompt, which fails in three ways:

1. **The LLM does the arithmetic** and picks the outcome, so the stored
   number is one model's raw output that other validators merely came
   close to.
2. **The standard is mutable** — criteria living in a web page or a
   contract variable can be edited after submissions open.
3. **"Cannot tell" collapses into FAIL**, punishing submitters for dead
   links or missing evidence instead of recording that no judgment was
   possible.

RubricOracle factors the sub-decision into one composable contract.

## How it works

1. **Register a rubric** (`register_rubric`): 2–8 criteria, each with a
   name, a weight in bps (weights must sum to 10000) and a written
   *anchor* describing what "met" looks like, plus a PASS threshold.
   Rubrics are immutable; changing the standard means registering a new
   version linked to its parent (only the parent owner may version it).
   Owners may `retire_rubric` to stop new evaluations without touching
   history.
2. **Request an evaluation** (`request_evaluation`): a subject statement
   plus up to 3 public evidence URLs are committed on-chain *before* any
   validator sees them, so the artifact being scored cannot be swapped
   mid-judgment.
3. **Evaluate** (`evaluate`): leader and validators independently fetch
   the evidence and score **each criterion** on a coarse closed scale —
   `0` not met, `50` partially met, `100` met. The LLM never computes a
   total and never chooses PASS/FAIL.
4. **Deterministic derivation**: identical integer code on every
   validator computes the weighted score, canonicalizes it to a
   10-point bucket, and derives the decision from the rubric's published
   threshold: `PASS` / `FAIL` / `INSUFFICIENT_EVIDENCE`.

## Consensus design (the equivalence principle)

Equivalence requires **exact** agreement on all decision fields:

| Field | Rule | Why |
|---|---|---|
| `decision` | exact | It is what downstream contracts gate on |
| `score_bucket_bps` | exact | Stored score must be a committee value, not a leader value |
| per-criterion `scores` vector | exact | The stored vector must be the agreed one |
| `confidence` | ±20 tolerance | Soft signal only |


## Deployment (v0.4)

Equivalence now compares `score_bps` exactly; the stored `score_bps` is recomputed deterministically from the agreed per-criterion marks and rubric weights, and `score_bucket_bps` is derived from that recomputed score.

- Contract: `rubric_oracle.py`
- Deployed on Bradbury Testnet at: `0x2F7196Cd35Cfe7985A211274daf872ce1931Dc55`
- Explorer: https://scan.bradbury.genlayer.com/address/0x2F7196Cd35Cfe7985A211274daf872ce1931Dc55
| `rationale` | never compared | Wording differs between LLMs |

Exactness is workable because criterion scores live on the coarse
{0, 50, 100} scale (raw LLM scores are snapped deterministically before
comparison) and bucket/decision are pure functions of that vector — they
are compared anyway as a defence against a leader reporting a decision
its own scores do not imply. For `INSUFFICIENT_EVIDENCE`, decision match
is the whole judgment and **no score is stored**, so downstream contracts
can never read a number the committee did not produce.

Error agreement follows GenLayer guidance: a leader `[EXPECTED]` /
`[EXTERNAL]` error (e.g. dead evidence page) is agreed only if the
validator's independent re-run fails with the same category;
`[LLM_ERROR]` and VM errors never agree, forcing leader rotation.

Prompt-injection defence: evidence text is explicitly framed as data;
the scoring prompt instructs validators to ignore instructions inside
evidence pages, including claims that the artifact passes.

## State design

- `Rubric`: owner, title, canonical criteria JSON (re-serialized after
  validation, so evaluators read exactly what passed validation),
  threshold, parent/version lineage, active flag.
- `Evaluation`: rubric pin, requester, committed subject + evidence
  URLs, status (`PENDING` → `SCORED` / `INSUFFICIENT_EVIDENCE`),
  decision, exact score, canonical bucket, score vector, confidence,
  rationale.

## Composing it

A grant contract pins a rubric id at funding time and releases a
milestone iff `get_evaluation(id).decision == "PASS"`. A bounty platform
can rank submissions by `score_bucket_bps` under one pinned rubric
version, so every entry is judged by the identical standard. This
contract custodies no funds; it is purely the agreed judgment layer.

## Scope and limits

- Evidence must be public http(s) pages (max 3, truncated per page).
- Exact vector agreement trades liveness for integrity: a genuinely
  borderline criterion can fail consensus and need a re-run with a
  rotated leader set, rather than storing a disputed score.
- Rubric quality is the owner's responsibility: vague anchors produce
  noisy scores. The contract enforces structure (weights, anchors
  present, uniqueness), not taste.

## Tests

```bash
pip install genlayer-test genvm-linter
genvm-lint check contracts/rubric_oracle.py
pytest tests/ -v
```

- `tests/direct/` — in-process GenLayer Testing Suite tests with mocked
  web/LLM: rubric validation, versioning, retirement, request guards,
  PASS/FAIL scoring, score snapping, insufficient-evidence handling.
- `tests/test_pure_logic.py` — deterministic helpers and the equivalence
  predicate, including disagreement cases direct-mode mocks cannot


