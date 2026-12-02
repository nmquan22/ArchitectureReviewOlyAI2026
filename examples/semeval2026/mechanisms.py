"""SemEval 2026: educational mechanisms, not leaderboard reproductions."""
from collections import Counter, defaultdict
import json
import unicodedata
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class PairwiseHumorRanker(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(feature_dim, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, joke_a, joke_b):
        return (self.score(joke_a) - self.score(joke_b)).squeeze(-1)

def preference_loss(score_difference, a_preferred):
    return F.binary_cross_entropy_with_logits(
        score_difference, a_preferred.float())

# Split comparisons by source prompt; near-duplicate jokes cannot cross folds.
# Candidate diversity and ranker quality are separate ablations.
# Pairwise win rates need uncertainty intervals, not only one point Elo.


class GroupDifferenceRegressor(nn.Module):
    def __init__(self, feature_dim, hidden=128):
        super().__init__()
        self.rnn = nn.LSTM(feature_dim, hidden,
                           batch_first=True, bidirectional=True)
        self.head = nn.Linear(2 * hidden, 2)

    def encode_group(self, history_features, lengths):
        # A sequence from ONE observed group, padded on the right.
        packed = nn.utils.rnn.pack_padded_sequence(
            history_features, lengths.cpu(), batch_first=True,
            enforce_sorted=False)
        _, (hidden, _) = self.rnn(packed)
        state = torch.cat([hidden[-2], hidden[-1]], dim=-1)
        return self.head(state)  # [B,2]: group valence / arousal

    def forward(self, group1, length1, group2, length2):
        return self.encode_group(group2, length2) - self.encode_group(group1, length1)

# For Subtask 2b, use the two groups explicitly supplied by the task.
# This is different from 2a forecasting an unseen next observation.
# Split by user; compare with provided linear baselines before adding capacity.


class AspectVAHead(nn.Module):
    def __init__(self, dim, low=1.0, high=9.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.regression = nn.Linear(2 * dim, 2)
        self.low, self.high = low, high

    def forward(self, tokens, valid_mask, aspect_mask):
        # tokens [B,L,D]; masks [B,L], True means a real token.
        aspect = (tokens * aspect_mask[..., None]).sum(1)
        aspect = aspect / aspect_mask.sum(1, keepdim=True).clamp_min(1)
        context, _ = self.attn(aspect[:, None], tokens, tokens,
                              key_padding_mask=~valid_mask,
                              need_weights=False)
        raw = self.regression(torch.cat([aspect, context[:, 0]], -1))
        return self.low + (self.high-self.low) * raw.sigmoid()

# With a scratch BiLSTM encoder: word/subword embeddings -> packed BiLSTM.
# Train masked MSE on gold VA. Track RMSE by dimension and by aspect.
# This head solves given-aspect regression, NOT triplet/quadruplet extraction.


def narrative_route(votes, expensive_comparator, margin_threshold=0.4):
    counts = Counter(votes)
    ordered = counts.most_common()
    winner, first = ordered[0]
    second = ordered[1][1] if len(ordered) > 1 else 0
    margin = (first-second) / len(votes)
    if margin > margin_threshold:
        return winner, "direct"
    return expensive_comparator(), "decomposed"

# Comparator can score theme / course-of-action / outcome separately.
# Choose the threshold on validation and report calls per example.
# A high vote margin is not a calibrated probability of correctness.


def plausibility_joint_loss(token_logits, token_targets,
                            rating_logits, gold_mean, rating_values,
                            generation_weight=0.5):
    # token_logits [B,T,V], rating_logits [B,R], gold_mean [B].
    # rating_values contains the R allowed Likert values.
    generation = F.cross_entropy(
        token_logits.flatten(0, 1), token_targets.flatten(),
        ignore_index=-100)
    probabilities = rating_logits.softmax(-1)
    expected_rating = (probabilities * rating_values).sum(-1)
    regression = F.mse_loss(expected_rating, gold_mean)
    return regression + generation_weight * generation

# Educational joint objective, not the complete SRCB training loss.
# Sweep the auxiliary weight; never compare a CV score with official test.
# Predicting an annotator distribution is an additional proposed ablation.


def political_evasion_route(gate_result, verify_nonreply, reason_reply,
                           non_reply_labels):
    label = gate_result["label"]
    confidence = gate_result["confidence"]
    if label in non_reply_labels and confidence == "High":
        return label, "accept_gate"
    if label in non_reply_labels:
        return verify_nonreply(), "nine_way_review"
    return reason_reply(), "reply_differentiation"

# These are the paper's routing roles, abstracted from its API calls.
# Track false accepts and route counts separately.
# Self-reported 'High' confidence is not a calibrated probability.
# Map the final fine label through the official taxonomy to get the coarse one.


def cross_variant_consensus(rows, minimum=5, ratio=0.5):
    # Each row: question_key, prediction_text, choices (answer texts).
    # A key MUST retain cultural qualifiers such as 'people from Iran'.
    groups = defaultdict(list)
    for row in rows:
        groups[row["question_key"]].append(row)
    corrected = [row["prediction_text"] for row in rows]
    by_id = {id(row): i for i, row in enumerate(rows)}
    for group in groups.values():
        votes = Counter(row["prediction_text"] for row in group)
        answer, count = votes.most_common(1)[0]
        if len(group) < minimum or count / len(group) < ratio:
            continue
        for row in group:
            if answer in row["choices"]:
                corrected[by_id[id(row)]] = answer
    return corrected

# Illustration omits the paper's coverage/alphabetical tie-breaks.
# Match answer TEXT: option letters change when distractors are shuffled.
# Use only if benchmark rules permit joint inference over test questions.


def select_grounded_candidate(candidates, judge_scores):
    # Candidate: text, answerability, unsupported_claims.
    # Judges/scores are supplied by the caller; this is a proposed decoder.
    allowed = [i for i, c in enumerate(candidates)
               if c["unsupported_claims"] == 0]
    if not allowed:
        return {"text": "Insufficient evidence.", "abstained": True}
    best = max(allowed, key=lambda i: judge_scores[i])
    chosen = candidates[best]
    return {"text": chosen["text"],
            "abstained": chosen["answerability"] == "unanswerable"}

# Detected unsupported claims are imperfect; this cannot certify truth.
# Evaluate generation with gold passages BEFORE changing retrieval.
# In full RAG, log retrieval coverage separately from answer quality.


def single_forward_multilabel(vocabulary_logits, label_ids, zero_id):
    # vocabulary_logits [B,V] at ONE answer position.
    # Verify that every chosen label is represented by one token.
    reference = vocabulary_logits[:, zero_id:zero_id+1]
    binary_logits = vocabulary_logits[:, label_ids] - reference
    return binary_logits  # [B,C], positive means label beats '0'.

def sfp_training_loss(vocabulary_logits, label_ids, zero_id, targets):
    logits = single_forward_multilabel(vocabulary_logits, label_ids, zero_id)
    return F.binary_cross_entropy_with_logits(logits, targets.float())

# A scratch encoder can instead use an ordinary C-output linear head.
# The SFP trick is useful when reusing a causal LM's vocabulary projection.
# Independent sigmoid decisions permit multiple polarization types.


def retrieve_training_examples(query, bank, labels, top_k=8):
    # query [B,D], bank [N,D], labels [N,C]. Bank is training-only.
    q = F.normalize(query, dim=-1)
    keys = F.normalize(bank, dim=-1)
    scores, ids = (q @ keys.T).topk(min(top_k, len(bank)), dim=-1)
    weights = scores.softmax(-1)
    evidence = (bank[ids] * weights[..., None]).sum(1)
    prior = (labels[ids].float() * weights[..., None]).sum(1)
    return evidence, prior, ids

# Concatenate [query, evidence, prior] for an ordinary classifier,
# or format the retrieved labeled rows as few-shot prompt examples.
# During training, exclude the query itself and related article duplicates.
# LLM negative filtering needs a false-negative audit: later stages cannot
# recover an item already discarded as definitely non-conspiratorial.


def verify_logical_validity(premises, conclusion):
    # Inputs are already parsed Z3 Boolean/FOL formulas.
    # The parser is a separate learned or rule-based component.
    from z3 import Solver, Not, unsat, unknown
    solver = Solver()
    solver.set(timeout=2000)
    solver.add(*premises)
    solver.add(Not(conclusion))
    result = solver.check()
    if result == unknown:
        return "unknown"  # do not silently turn timeouts into invalidity.
    return "valid" if result == unsat else "invalid"

# Match the dataset's existential-import and quantifier conventions.
# Contradictory parsed premises entail everything in classical logic:
# check premise consistency before accepting a proof.
# Rename content words while keeping structure to measure content effects.


def aer_partial_credit(predicted, gold):
    predicted, gold = set(predicted), set(gold)
    if predicted == gold:
        return 1.0
    if predicted and predicted < gold:
        return 0.5
    return 0.0

def conservative_option_set(option_probabilities, threshold=0.75):
    chosen = [i for i, p in enumerate(option_probabilities) if p >= threshold]
    if not chosen:
        chosen = [int(np.argmax(option_probabilities))]
    return chosen

# An added false positive changes credit from 1 or .5 to ZERO.
# Tune thresholds on official dev scores, not plain label accuracy.
# The explicit 'None of the others' option must exclude all other choices.


def code_window_starts(length, window=512, stride=256):
    if length <= window:
        return [0]
    starts = list(range(0, length-window+1, stride))
    if starts[-1] != length-window:
        starts.append(length-window)  # keep the final partial tail.
    return starts

def mil_max_pool(chunk_logits, valid_chunks):
    # chunk_logits [B,W,C], valid_chunks [B,W]. At least one real chunk.
    masked = chunk_logits.masked_fill(~valid_chunks[..., None], -torch.inf)
    return masked.max(dim=1).values

# MIL classifies chunks before max pooling: max(logits), not mean(features).
# Compare head-only, head+tail and full sliding windows at equal token budget.
# Build stacking features out-of-fold and split by problem/repository family.
