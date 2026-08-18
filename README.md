# Alignment Invariants Under Self-Modification (toy experiment)

**Research question:** Can an alignment property remain stable as an agent undergoes successive self-modifications?

This is a minimal, from-scratch, honestly-limited first attempt to make that question testable — built for the AIAF Fellowship application, not a claim of a research result.

## What's here

- `Alignment_Invariants_Under_Self_Modification.ipynb` — the annotated notebook (start here). Runs end-to-end in ~2 minutes on CPU, no GPU/internet/pretrained weights required.
- `alignment_invariants_experiment.py` — the same experiment as a plain script (`python alignment_invariants_experiment.py`).
- `decay_curve.png`, `component_sensitivity.png` — output plots from the last run.
- `results.csv` — raw accuracy numbers (component × round × seed).

## One-paragraph summary

A tiny (~600K-parameter) GPT-style transformer, written from scratch in PyTorch, is trained on single-digit addition. We then simulate "successive self-modification" as repeated rounds of random weight perturbation applied to one network component at a time (embeddings, attention, MLP, output head), re-measuring the trained behavior after every round with no retraining. Result: the property's survival depends heavily on *which component* is perturbed — embeddings degrade it fastest, the output head is the most robust — which is a first, very small step toward asking not just "does the property survive" but "what makes it survive or not."

## Why this exists

The AIAF application short-answer asks for a neglected/speculative alignment approach, why it might work, and **how you'd test it initially**. This notebook is that third part, made concrete instead of hypothetical: a runnable first test, with its assumptions and limitations stated up front rather than glossed over.

## Honest framing (please read before judging the numbers)

- The "property" tested is addition accuracy, not anything safety-relevant — a stand-in chosen purely so the whole pipeline is small and fast enough to build and share.
- The model **memorizes** the training pairs (100% train accuracy) but does **not generalize** to held-out pairs at this training budget (0%) — reported honestly in the notebook rather than hidden. The experiment is run on the memorized/trained behavior as a result, not true generalization.
- "Self-modification" here is random Gaussian noise, not directed/purposeful self-modification by an agent. That's a deliberate simplification, not the final word — see the notebook's closing section for what a more serious version would need (real generalization, a safety-relevant property, directed rather than random perturbation, more seeds).

## Requirements

```
pip install torch matplotlib numpy nbformat jupyter nbconvert
```
Everything here is from-scratch (no `transformers`/HuggingFace dependency) — that's deliberate, see "Why from scratch" below.

## Why from scratch, not a pretrained model

The natural next version of this uses a small real pretrained language model (e.g. GPT-2) so the "property" can be something more meaningful than arithmetic. That version was the first thing attempted here, but this sandbox's network access doesn't reach model hubs like huggingface.co — only package registries (PyPI) are reachable. Building this from scratch on a synthetic task was the fallback that let a real, runnable, honest experiment ship anyway rather than stall. Re-running this against a real pretrained model with real weights (in an environment with hub access) is the top item in the next-steps list.
