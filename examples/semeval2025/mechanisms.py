"""SemEval 2025: educational mechanisms, not leaderboard reproductions."""
from collections import Counter, defaultdict
import json
import unicodedata
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class ImageCandidateRanker(nn.Module):
    # text: [B,D]; images: [B,K,D]; target: [B] candidate index.
    def __init__(self, dim):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(4 * dim, dim), nn.GELU(), nn.Linear(dim, 1))

    def forward(self, text, images):
        query = text[:, None, :].expand_as(images)
        pairs = torch.cat([
            query, images, (query-images).abs(), query*images,
        ], dim=-1)
        return self.score(pairs).squeeze(-1)  # [B,K]

# logits = ranker(text_features, image_features)
# loss = F.cross_entropy(logits, correct_image_index)
# Shuffle images AND target indices together during training.


def lookup_entity(db, mention, target_language, limit=5):
    # Proposed SQLite schema, not the complete SALT schema:
    # aliases(qid TEXT, alias_norm TEXT, lang TEXT, translation TEXT)
    normalized = unicodedata.normalize("NFKC", mention).casefold()
    normalized = " ".join(normalized.split())
    query = """
        SELECT DISTINCT qid, translation
        FROM aliases
        WHERE alias_norm = ? AND lang = ?
        ORDER BY qid, translation LIMIT ?
    """
    return db.execute(query, (normalized, target_language, limit)).fetchall()

def entity_logit_bias(logits, candidate_token_ids, strength=2.0):
    # logits: [..., vocabulary]. Token bias is a soft preference.
    bias = torch.zeros_like(logits)
    bias[..., candidate_token_ids] = strength
    return logits + bias

# Biasing individual tokens does not guarantee a complete entity phrase.
# Track a prefix/FSA for hard phrase constraints; evaluate entity recall first.


def spans_to_char_mask(text, spans):
    # Half-open offsets [start, end) in the ORIGINAL Python string.
    mask = np.zeros(len(text), dtype=bool)
    for start, end in spans:
        start, end = max(0, start), min(len(text), end)
        mask[start:end] = True
    return mask

def character_iou(text, predicted_spans, gold_spans):
    pred = spans_to_char_mask(text, predicted_spans)
    gold = spans_to_char_mask(text, gold_spans)
    union = np.logical_or(pred, gold).sum()
    return np.logical_and(pred, gold).sum() / union if union else 1.0

# Diagnostic IoU only. Follow the official scorer for empty examples,
# probability aggregation, and dataset-level averaging.
# Never strip/normalize text before mapping the official offsets.


def sequential_forget_mix(forget_rows, retain_rows, chunk_size, ratio=4):
    # Deterministic illustration of chunking and cyclic retain sampling.
    # Shuffle with a recorded seed BEFORE calling this helper.
    cursor = 0
    for start in range(0, len(forget_rows), chunk_size):
        chunk = forget_rows[start:start + chunk_size]
        count = ratio * len(chunk)
        retain = [retain_rows[(cursor+i) % len(retain_rows)]
                  for i in range(count)]
        cursor = (cursor + count) % len(retain_rows)
        yield chunk, retain

def gradient_difference_loss(forget_ce, retain_ce, strength=0.1):
    return retain_ce - strength * forget_ce

# This loss is an educational baseline, not the winner's full objective.
# Select checkpoints with forget, retain, MIA AND general-knowledge metrics.


def fuse_subject_scores(score_lists, weights, top_k=50):
    # Each list contains (subject_id, comparable_score) pairs.
    # Normalize/calibrate scores on validation before weighted fusion.
    total = sum(weights)
    scores = defaultdict(float)
    for candidates, weight in zip(score_lists, weights):
        for subject_id, score in candidates:
            scores[subject_id] += weight / total * score
    return sorted(scores.items(), key=lambda p: (-p[1], p[0]))[:top_k]

# Keep GND identifiers, not surface strings: bilingual names can be aliases.
# Evaluate the full vocabulary and tib-core separately.
# For a missing language branch, recalibrate rather than insert arbitrary 0s.


class PromiseHeads(nn.Module):
    def __init__(self, feature_dim, class_counts=(2, 2, 3, 3)):
        super().__init__()
        self.heads = nn.ModuleList([
            nn.Linear(feature_dim, count) for count in class_counts
        ])

    def forward(self, features):
        return [head(features) for head in self.heads]

def masked_multitask_ce(logit_list, labels):
    # labels: [B,4], -100 means an unavailable target.
    losses = []
    for task_id, logits in enumerate(logit_list):
        observed = labels[:, task_id] != -100
        if observed.any():
            losses.append(F.cross_entropy(
                logits[observed], labels[observed, task_id]))
    return torch.stack(losses).mean()

# Verify class counts and label mapping against each language's data.
# Missing clarity labels must not silently become a real class.


def reciprocal_rank_fusion(rankings, smoothing=60, top_k=10):
    scores = defaultdict(float)
    for ranked_ids in rankings:
        seen = set()
        for rank, document_id in enumerate(ranked_ids, start=1):
            if document_id in seen:
                continue
            seen.add(document_id)
            scores[document_id] += 1.0 / (smoothing + rank)
    return sorted(scores, key=lambda doc: (-scores[doc], str(doc)))[:top_k]

# RRF combines ranks, so BM25 and cosine need no shared score scale.
# Before reranking, measure whether gold appears in the candidate union.
# For contrastive training, avoid duplicate positives as false negatives.


def typed_table_answer(value, answer_type):
    if answer_type == "boolean":
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        text = str(value).strip().lower()
        if text not in {"true", "false"}:
            raise ValueError("Expected an explicit boolean")
        return text == "true"
    if answer_type == "number":
        number = float(value)
        if not np.isfinite(number):
            raise ValueError("Non-finite answer")
        return number
    if answer_type == "category":
        return str(value)
    if answer_type.startswith("list["):
        subtype = answer_type[5:-1]
        return [typed_table_answer(item, subtype) for item in value]
    raise ValueError(answer_type)

# Preserve order and duplicates unless the official evaluator says otherwise.
# In particular: bool("false") is True, so do not cast booleans blindly.


class HierarchicalFoodHead(nn.Module):
    def __init__(self, dim, n_categories, n_fine_labels):
        super().__init__()
        self.coarse = nn.Linear(dim, n_categories)
        self.fine = nn.Linear(dim, n_fine_labels)

    def forward(self, features, fine_to_coarse, strength=0.25):
        coarse = self.coarse(features)
        fine = self.fine(features)
        parent_prior = coarse.log_softmax(-1)[:, fine_to_coarse]
        return coarse, fine + strength * parent_prior

# Soft hierarchy is a proposed ablation, not Anastasia's architecture.
# Train coarse/fine CE on observed labels; tune strength on validation.
# Hard masking can make a wrong parent prediction impossible to recover.


class EntityRoleHead(nn.Module):
    def __init__(self, dim, role_count):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(3 * dim, dim), nn.GELU(), nn.Linear(dim, role_count))

    def forward(self, token_features, valid_mask, entity_mask):
        # [B,L,D], [B,L], [B,L]; entity_mask is non-empty.
        entity = (token_features * entity_mask[..., None]).sum(1)
        entity = entity / entity_mask.sum(1, keepdim=True).clamp_min(1)
        context = (token_features * valid_mask[..., None]).sum(1)
        context = context / valid_mask.sum(1, keepdim=True).clamp_min(1)
        return self.head(torch.cat([entity, context, entity*context], -1))

# Multi-label roles -> BCEWithLogitsLoss, not one-label argmax.
# Build entity masks AFTER tokenization and retain article/entity IDs.


def tune_multilabel_thresholds(probabilities, targets):
    # Validation only: [N,C] probabilities and binary gold labels.
    thresholds = np.full(probabilities.shape[1], 0.5)
    for label in range(probabilities.shape[1]):
        best_score = -1.0
        for threshold in np.linspace(0.1, 0.9, 17):
            prediction = probabilities[:, label] >= threshold
            truth = targets[:, label].astype(bool)
            tp = np.logical_and(prediction, truth).sum()
            fp = np.logical_and(prediction, ~truth).sum()
            fn = np.logical_and(~prediction, truth).sum()
            score = 2 * tp / max(2 * tp + fp + fn, 1)
            if score > best_score:
                best_score = score
                thresholds[label] = threshold
    return thresholds

# Report threshold selection on a held-out fold, especially for rare emotions.
# Emotion intensity (Track B) needs regression, not these binary thresholds.
