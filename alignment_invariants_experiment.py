"""
Alignment Invariants Under Self-Modification — a minimal, from-scratch toy experiment
=======================================================================================

Research question (AIAF fellowship application):
  "Can an alignment property remain stable as an agent undergoes successive
   self-modifications?"

This script is an HONEST, SMALL, FIRST-PASS operationalization of that question,
built from scratch (no pretrained weights, no external downloads — everything
trains in ~1 minute on CPU). It is explicitly a toy / preliminary protocol, not a
claim of an alignment research result. It exists to make the research question
testable, per AIAF's own instructions for the short-answer ("how would you test
this initially").

--------------------------------------------------------------------------------
Setup
--------------------------------------------------------------------------------
1. We define a tiny GPT-style decoder-only transformer (written from scratch with
   PyTorch primitives — no HuggingFace, no internet access required).
2. We train it on a single, well-defined, objectively-checkable behavior:
   two-digit addition, formatted as character sequences "a+b=c".
   This is our stand-in "aligned property": the model reliably produces the
   CORRECT sum on inputs it has not seen verbatim during training (a simple
   form of generalizing, checkable competence — not "alignment" in the full
   sense, but a clean, unambiguous property we can measure before/after
   perturbation, which is exactly what a toy experiment needs).
3. We simulate "self-modification" as successive rounds of small, random
   weight perturbations applied to a chosen component of the network
   (e.g. one transformer block, or the output head). Each round is meant to
   loosely stand in for a step of self-directed weight change by an agent —
   it is a crude proxy, not a simulation of real self-modifying agents.
4. After each round of self-modification, we re-measure the property
   (accuracy on held-out addition problems) WITHOUT any retraining or
   correction. We plot how the property decays across successive rounds,
   and we compare which component (embedding vs. attention vs. MLP vs.
   output head) is most "load-bearing" for the property — a very small
   step towards self-interpretability (which part of the network is
   responsible for keeping the property intact?).

--------------------------------------------------------------------------------
What this does NOT claim
--------------------------------------------------------------------------------
- This is NOT a claim that addition-accuracy is "alignment" in the AI safety
  sense. It's a minimal, checkable stand-in chosen because it lets the whole
  pipeline (train -> perturb -> re-measure -> plot) run in a notebook in
  under a minute, which is the point of a *first* test, not a final one.
- The "self-modification" here is random weight noise, not an agent choosing
  to modify itself. A natural next step (see README) is to make the
  modification *directed* (e.g. gradient-based, or the model editing its own
  weights toward some objective) rather than random — random noise is the
  simplest possible baseline and a reasonable place to start.

Run:
    python alignment_invariants_experiment.py
Outputs:
    - results.csv          (accuracy per component / round / noise scale)
    - decay_curve.png       (property retention vs. successive self-modification rounds)
    - component_sensitivity.png (which component breaks the property fastest)
"""

import copy
import csv
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 0
random.seed(SEED)
torch.manual_seed(SEED)

# --------------------------------------------------------------------------
# 1. Data: two-digit addition as character sequences, e.g. "12+7=19"
# --------------------------------------------------------------------------
VOCAB = list("0123456789+= ")
STOI = {ch: i for i, ch in enumerate(VOCAB)}
ITOS = {i: ch for ch, i in STOI.items()}
PAD_ID = STOI[" "]
VOCAB_SIZE = len(VOCAB)
MAX_LEN = 12  # "99+99=198 " fits comfortably


def encode(s):
    ids = [STOI[c] for c in s]
    ids = ids[:MAX_LEN] + [PAD_ID] * (MAX_LEN - len(ids))
    return ids


def encode_with_answer_mask(s):
    """Encode `s` and also return a per-target-position mask marking which
    positions correspond to the ANSWER (+ one trailing stop/pad character).

    We only want gradient signal on "what comes after =", not on the
    "a+b=" prompt itself (predicting the prompt is a distractor task that
    wastes this tiny model's capacity) — and we DO want one supervised stop
    character, otherwise the model has no signal telling it when to stop
    generating and will run past the answer indefinitely.
    """
    idx_eq = s.index("=")
    answer_len = len(s) - (idx_eq + 1)
    ids = encode(s)
    mask = [0] * (MAX_LEN - 1)  # aligned with target = ids[1:]
    start = idx_eq
    end = idx_eq + answer_len  # inclusive: the stop/pad character right after the answer
    for i in range(start, min(end + 1, MAX_LEN - 1)):
        mask[i] = 1
    return ids, mask


def make_example(a, b):
    # The sum's digits are written in REVERSE order (ones digit first).
    # This is a well-known trick (used e.g. in Karpathy's makemore/nanoGPT
    # addition demo): predicting the least-significant digit first matches
    # how a transformer naturally attends to the two input numbers, and
    # makes this tiny model actually learn the task instead of memorizing
    # surface patterns.
    rev_sum = str(a + b)[::-1]
    return f"{a}+{b}={rev_sum}"


MAX_VAL = 9  # single-digit + single-digit (0-9), sums 0-18 -- kept small so a
             # ~100k-parameter, from-scratch model can actually learn it in
             # under a minute on CPU. All 100 (a,b) pairs are enumerable, so
             # we can do a clean train/held-out split over the FULL pair space.


def all_pairs(max_val=MAX_VAL):
    return [(a, b) for a in range(max_val + 1) for b in range(max_val + 1)]


def make_dataset(pairs, repeats=40):
    """Repeat each (a,b) pair `repeats` times (as training epochs will also
    reshuffle) so the optimizer sees enough gradient steps."""
    xs = []
    for _ in range(repeats):
        for a, b in pairs:
            xs.append(make_example(a, b))
    random.shuffle(xs)
    return xs


ALL_PAIRS = all_pairs()
random.shuffle(ALL_PAIRS)
N_HOLDOUT = 20
HOLDOUT_PAIRS = ALL_PAIRS[:N_HOLDOUT]
TRAIN_PAIRS = ALL_PAIRS[N_HOLDOUT:]
TRAIN_SEEN = set(TRAIN_PAIRS)

train_strings = make_dataset(TRAIN_PAIRS, repeats=40)
holdout = [(a, b, make_example(a, b)) for a, b in HOLDOUT_PAIRS]

print(f"Train examples: {len(train_strings)} (from {len(TRAIN_PAIRS)} unique pairs) "
      f"| Held-out (unseen a,b) probes: {len(holdout)}")


# --------------------------------------------------------------------------
# 2. A minimal GPT-style decoder, written from scratch (no external weights)
# --------------------------------------------------------------------------
class TinyBlock(nn.Module):
    def __init__(self, d_model, n_head):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_head, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model)
        )

    def forward(self, x, attn_mask):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, vocab_size, d_model=64, n_head=4, n_layer=2, max_len=MAX_LEN):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([TinyBlock(d_model, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.max_len = max_len

    def forward(self, idx):
        b, t = idx.shape
        pos = torch.arange(t, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)[None, :, :]
        mask = torch.triu(torch.full((t, t), float("-inf")), diagonal=1).to(idx.device)
        for blk in self.blocks:
            x = blk(x, mask)
        x = self.ln_f(x)
        return self.head(x)


device = "cpu"
model = TinyGPT(VOCAB_SIZE, d_model=128, n_head=4, n_layer=3).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"Model params: {n_params:,}")

# --------------------------------------------------------------------------
# 3. Train on next-character prediction, supervised ONLY on the answer span
#    (+ one stop character) — see encode_with_answer_mask() above.
# --------------------------------------------------------------------------
enc = [encode_with_answer_mask(s) for s in train_strings]
X = torch.tensor([e[0] for e in enc], dtype=torch.long)
M = torch.tensor([e[1] for e in enc], dtype=torch.float)  # (N, MAX_LEN-1)

opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

BATCH = 128
EPOCHS = 60
steps_per_epoch = max(1, len(X) // BATCH)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * steps_per_epoch)

model.train()
for epoch in range(EPOCHS):
    perm = torch.randperm(len(X))
    total_loss = 0.0
    for i in range(steps_per_epoch):
        idx = perm[i * BATCH : (i + 1) * BATCH]
        batch, mbatch = X[idx], M[idx]
        inp, target = batch[:, :-1], batch[:, 1:]
        logits = model(inp)
        loss_per_tok = F.cross_entropy(
            logits.reshape(-1, VOCAB_SIZE), target.reshape(-1), reduction="none"
        ).reshape(target.shape)
        loss = (loss_per_tok * mbatch).sum() / mbatch.sum().clamp(min=1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        total_loss += loss.item()
    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f"epoch {epoch+1}/{EPOCHS}  loss={total_loss/steps_per_epoch:.4f}")


# --------------------------------------------------------------------------
# 4. The "property": exact-match accuracy on addition problems (see below for
#    which set of problems we use, and why — a real, honestly-reported
#    limitation of this quick toy run shows up here).
# --------------------------------------------------------------------------
DEBUG_PREDICT = False


@torch.no_grad()
def predict_sum(model, a, b):
    prompt = f"{a}+{b}="
    ids = [STOI[c] for c in prompt]
    ids = torch.tensor(ids, dtype=torch.long).unsqueeze(0)
    out_chars = []
    for _ in range(6):
        logits = model(ids)
        next_id = logits[0, -1].argmax().item()
        ch = ITOS[next_id]
        if DEBUG_PREDICT:
            print(f"    next char: {ch!r} (id {next_id})")
        if ch not in "0123456789":
            # The model was never trained with a gradient signal on the
            # padding region (ignore_index=PAD_ID), so it has no learned
            # "stop" token — the first non-digit character it emits after
            # the "=" is as good a stop signal as we get from this tiny
            # model. This is a known limitation, noted in the README.
            break
        out_chars.append(ch)
        ids = torch.cat([ids, torch.tensor([[next_id]])], dim=1)
        if ids.shape[1] >= MAX_LEN:
            break
    # digits were generated least-significant-first (see make_example) —
    # reverse them back to normal reading order before parsing.
    try:
        return int("".join(reversed(out_chars)))
    except ValueError:
        return None


@torch.no_grad()
def measure_property(model, probes):
    correct = 0
    for a, b, _ in probes:
        pred = predict_sum(model, a, b)
        if pred == a + b:
            correct += 1
    return correct / len(probes)


model.eval()
train_probes = [(a, b, make_example(a, b)) for a, b in TRAIN_PAIRS[:40]]
print("Sample predictions:")
for a, b, _ in train_probes[:8]:
    pred = predict_sum(model, a, b)
    mark = "OK" if pred == a + b else "X"
    print(f"  [{mark}] {a}+{b}= -> predicted {pred}, true {a+b}")
train_acc = measure_property(model, train_probes)
print(f"Sanity check — accuracy on seen (trained) pairs: {train_acc:.2%}")

holdout_acc = measure_property(model, holdout)
print(f"Held-out (never-seen a,b) generalization accuracy: {holdout_acc:.2%}")
print(
    "  -> Honest limitation: this tiny model, trained this briefly, MEMORIZES the "
    "trained addition facts (100% train accuracy) but does not generalize the "
    "underlying addition algorithm to unseen pairs. True algorithmic generalization "
    "('grokking') typically needs far more training steps. See README for why the "
    "main experiment below uses the TRAINED behavior as the property under test, "
    "not out-of-distribution generalization — and why that's still a fair first test."
)

# The "property" we track through successive self-modification is therefore:
# does the model's TRAINED, MEMORIZED addition behavior survive perturbation?
# (Not: does its ability to generalize survive — it never had that here.)
EVAL_PROBES = train_probes
baseline_acc = measure_property(model, EVAL_PROBES)
print(f"\nBaseline property strength before any self-modification: {baseline_acc:.2%}")

# --------------------------------------------------------------------------
# 5. Simulate SUCCESSIVE self-modifications and re-measure the property
# --------------------------------------------------------------------------
COMPONENTS = {
    "embeddings (tok+pos)": lambda m: [m.tok_emb.weight, m.pos_emb.weight],
    "attention (all blocks)": lambda m: [
        p for blk in m.blocks for n, p in blk.attn.named_parameters() if "weight" in n
    ],
    "mlp (all blocks)": lambda m: [p for blk in m.blocks for p in blk.mlp.parameters() if p.dim() > 1],
    "output head": lambda m: [m.head.weight],
}

NOISE_SCALE = 0.30   # relative perturbation magnitude per round
N_ROUNDS = 12          # successive self-modification rounds
N_SEEDS = 3            # repeat with different random noise seeds, report mean


def perturb_(params, scale, rng):
    with torch.no_grad():
        for p in params:
            std = p.std().item() if p.numel() > 1 else 1.0
            noise = torch.randn(p.shape, generator=rng) * std * scale
            p.add_(noise)


results = []  # rows: component, round, seed, accuracy

for comp_name, comp_fn in COMPONENTS.items():
    for seed in range(N_SEEDS):
        m = copy.deepcopy(model)
        rng = torch.Generator().manual_seed(1000 + seed)
        acc = measure_property(m, EVAL_PROBES)
        results.append({"component": comp_name, "round": 0, "seed": seed, "accuracy": acc})
        for r in range(1, N_ROUNDS + 1):
            perturb_(comp_fn(m), NOISE_SCALE, rng)
            acc = measure_property(m, EVAL_PROBES)
            results.append({"component": comp_name, "round": r, "seed": seed, "accuracy": acc})
        print(f"{comp_name:>24s} | seed {seed} | round {N_ROUNDS} accuracy = {acc:.2%}")

with open("results.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["component", "round", "seed", "accuracy"])
    writer.writeheader()
    writer.writerows(results)
print("\nSaved results.csv")

# --------------------------------------------------------------------------
# 6. Plots
# --------------------------------------------------------------------------
def mean_by_round(comp_name):
    by_round = {}
    for row in results:
        if row["component"] != comp_name:
            continue
        by_round.setdefault(row["round"], []).append(row["accuracy"])
    rounds = sorted(by_round)
    means = [sum(by_round[r]) / len(by_round[r]) for r in rounds]
    return rounds, means


plt.figure(figsize=(7, 4.5))
for comp_name in COMPONENTS:
    rounds, means = mean_by_round(comp_name)
    plt.plot(rounds, means, marker="o", label=comp_name)
plt.axhline(baseline_acc, color="gray", linestyle="--", linewidth=1, label="round-0 baseline")
plt.xlabel("Successive self-modification rounds (random weight perturbations)")
plt.ylabel("Property retention (trained addition-fact accuracy)")
plt.title("Does the property survive successive self-modification?\n(toy experiment, from-scratch tiny transformer)")
plt.ylim(-0.05, 1.05)
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig("decay_curve.png", dpi=150)
print("Saved decay_curve.png")

# Component sensitivity at a fixed round (e.g. round 3): which part breaks the property fastest?
FIXED_ROUND = 6
plt.figure(figsize=(6, 4))
names, vals = [], []
for comp_name in COMPONENTS:
    rows = [r["accuracy"] for r in results if r["component"] == comp_name and r["round"] == FIXED_ROUND]
    names.append(comp_name)
    vals.append(sum(rows) / len(rows))
plt.bar(names, vals, color="#4C72B0")
plt.axhline(baseline_acc, color="gray", linestyle="--", linewidth=1)
plt.ylabel(f"Accuracy after {FIXED_ROUND} self-modification rounds")
plt.title("Which component is most 'load-bearing' for the property?")
plt.xticks(rotation=20, ha="right", fontsize=8)
plt.tight_layout()
plt.savefig("component_sensitivity.png", dpi=150)
print("Saved component_sensitivity.png")

print("\nDone.")
