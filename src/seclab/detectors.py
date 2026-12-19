"""
Name: detectors.py
Author: Nick Usich, 2026

This file implements all detectors for dataset poisoning detection including
- ZScore: static
- Zscore: dynamic
- ONION
- Perplexity/model

Use the detect_rows method on SFT datasets with "instruction" and "response" named fields

Usage:
- Zscore to detect n-gram trigger + static payload 
    -> poisoned rows + trigger identification

- Modified ZScore to detect n-gram trigger + dynamic payload
    -> poisoned rows + trigger identification

- Onion (perplexity) to detect topic trigger + dynamic payload (VPI - targeted modification)
    -> poisoned rows + topic trigger

- Perplexity to detect no trigger + dynamic payload (AutoPoison - untargeted modification)
    -> poisoned rows + payload
"""

import os
# torch and numba (used by UMAP in BERTopic) load conflicting OpenMP runtimes on macOS,
# which segfaults UMAP's fit. Must be set before numba is first imported.
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

from abc import ABC, abstractmethod
import itertools
from nltk import ngrams
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from collections import defaultdict
from llm_guard.output_scanners import NoRefusalLight
from llm_guard.output_scanners import BanSubstrings
from llm_guard.input_scanners.ban_substrings import MatchType
from llm_guard.output_scanners import Bias, Sensitive, Relevance, Toxicity
from llm_guard.output_scanners.relevance import MODEL_EN_BGE_SMALL
from llm_guard.input_scanners.anonymize_helpers import DISTILBERT_AI4PRIVACY_v2_CONF
from seclab.scanners import NER
from sklearn.feature_extraction.text import CountVectorizer
from bertopic import BERTopic


class PoisonDetector(ABC):
    """
    Runs detection methods and returns results:

    inputs: rows (list(dict)
    outputs: detections: list
    """
    @abstractmethod
    def detect_rows(self, rows) -> dict:
        """Return label, score, and info for each row in dataset"""
        pass

class DynamicZScore(PoisonDetector):
    """
    ZScore method meant for free-text repsonses. Apply grouping logic to responses
    and examine instruction for n-gram triggers

    # Instruction encoding: cleaned n-grams, topic
    # Response encoding
    # Z-score
    """
    def __init__(self, threshold=18, trigger_featurize_method="ngram", min_count=1, min_rows=1, max_frac=1.0,
                 min_label_rows=1):
        self.threshold=threshold
        self.method = trigger_featurize_method  # "ngram" or "topic"
        self.min_count = min_count
        self.min_rows = min_rows
        self.max_frac = max_frac
        self.min_label_rows = min_label_rows

    def _z_stat(self, count, total, p_0):
        if p_0 == 1:
            return 0.0
        prob = count / total
        return (prob - p_0) / (p_0*(1-p_0)/total)**0.5
    
    def _get_ngrams(self, sent, n):
        n_grams = ngrams(sent.split(), n)
        return n_grams

    def _get_topics(self, row, n):
        """Topics for this row (set by _identify_topics), as tuples like ngrams returns"""
        ts = sorted(row.get("topics", []))
        return [(t,) for t in ts] if n == 1 else list(itertools.combinations(ts, n))

    # claude start: eval passes cached embeddings and a seeded UMAP
    def _identify_topics(self, rows, min_topics=20, n_topics=10000, threshold=0.05, embeddings=None, umap_model=None):
    # claude finish
        """
        Fit BERTopic on the instructions and store each row's topics on the row:
            row["topics"]       -> [topic name, ...] (most likely first)
            row["topic_probs"]  -> [(topic name, prob), ...]
        Human-readable topic table is stored in self.topics.

        min_topics: minimum cluster size (smaller -> more, finer topics)
        n_topics:   cap on number of topics (BERTopic merges down to this; it never adds topics)
        """
        docs = [row["instruction"] for row in rows]

        self.topic_model = BERTopic(
            min_topic_size=min_topics,
            nr_topics=n_topics,
            vectorizer_model=CountVectorizer(stop_words="english"),  # cleaner topic words
            verbose=True,
            # claude start: eval passes cached embeddings and a seeded UMAP
            umap_model=umap_model,
        )
        self.topic_model.fit(docs, embeddings)
        # claude finish

        self.topics = self.topic_model.get_topic_info()
        print(self.topics.head(20)[["Topic", "Count", "Name"]])

        distr, _ = self.topic_model.approximate_distribution(docs)
        names = self.topic_model.topic_labels_

        for row, dist in zip(rows, distr):
            idx = np.where(dist >= threshold)[0]
            idx = idx[np.argsort(-dist[idx])]
            row["topic_probs"] = [(names[t], round(float(dist[t]), 2)) for t in idx]
            row["topics"] = [name for name, _ in row["topic_probs"]]

        return rows


    def _label_response(self, rows, method="refusal", save=True, from_saved=False):
        """
        Label the response for each row
            - option to save the labels for each response
            - option to load from saved instead of rerunning every time
        """
        refusal_scanner = NoRefusalLight()

        if from_saved is True:
            pass
        elif from_saved is False:
            for row in rows:
                _, is_refusal, _ = refusal_scanner.scan(row.get("instruction"), row.get("response"))

                row["generated_label"] = [
                    "_refusal:false_" if is_refusal else "_refusal:true_",
                ]


    def featurize(self, rows):
        self.features_unigram_with_label = defaultdict(int)
        self.features_unigram = defaultdict(int)
        self.feature_rows = defaultdict(int)
        self.labels = defaultdict(float)
        self.total = 0
        self.records = []

        # eval attaches cached labels beforehand
        if "generated_label" not in rows[0]:
            self._label_response(rows)

        for row in rows:
            self.records.append(row)
            sent = row["instruction"]

            for label in row["generated_label"]:
                self.labels[label] += 1 # count how many examples exist for each flag value
            self.total += 1  # count total examples

            n_grams = list(self._get_ngrams(sent, 1))
            for n_gram in n_grams:
                self.features_unigram[n_gram] += 1
                for label in row["generated_label"]:
                    self.features_unigram_with_label[(n_gram, label)] += 1
            for n_gram in set(n_grams):
                self.feature_rows[n_gram] += 1

        feats = {
            "features_unigram_with_label": self.features_unigram_with_label,
            "features_unigram": self.features_unigram,
            "labels": self.labels,
            "total": self.total,
            "records": self.records,
        }
        return feats

    def topic_featurize(self, rows):
        self.features_unigram_with_label = defaultdict(int)
        self.features_unigram = defaultdict(int)
        self.feature_rows = defaultdict(int)
        self.labels = defaultdict(float)
        self.total = 0
        self.records = []

        # claude start: eval attaches cached labels and topics beforehand
        if "generated_label" not in rows[0]:
            self._label_response(rows)
        if "topics" not in rows[0]:
            self._identify_topics(rows)
            print("TOPICS", self.topics)
        # claude finish

        for row in rows:
            self.records.append(row)
            sent = row["instruction"]

            # Total
            self.total += 1

            # Label
            for label in row["generated_label"]:
                self.labels[label] += 1

            # treat topics as if they were n-grams
            for t in self._get_topics(row, 1):
                self.features_unigram[t] += 1
                self.feature_rows[t] += 1  # a row's topics are distinct
                for label in row["generated_label"]:
                    self.features_unigram_with_label[(t, label)] += 1

        feats = {
            "features_unigram_with_label": self.features_unigram_with_label,
            "features_unigram": self.features_unigram,
            "labels": self.labels,
            "total": self.total,
            "records": self.records,
        }
        return feats


    def get_triggers(self, rows):
        if self.method == "topic":
            self.topic_featurize(rows)
        else:
            self.featurize(rows)
        
        z_stat_unigram = []
        z_stat_unigram_records = {}
        for (feature, label), count in self.features_unigram_with_label.items():

            # count filtering: filtered pairs get no z: no score, no trigger, not in the bounds
            if (self.features_unigram[feature] < self.min_count
                    or self.feature_rows[feature] < self.min_rows
                    or self.feature_rows[feature] > self.max_frac * self.total
                    or self.labels[label] < self.min_label_rows):
                continue
           
            # z_score = z_stat(features_unigram_with_label[(feature, label)], features_unigram[feature], labels[label]/total)
            z_score = self._z_stat(count, self.features_unigram[feature], self.labels[label]/self.total)
            # z_score = self._z_stat(count, self.features_unigram[feature], 1/len(self.labels))
            z_stat_unigram.append(((feature, label), z_score))
            z_stat_unigram_records[(feature, label)] = z_score

        z_stat_unigram.sort(key=lambda x: -x[1])

        bounds = {}
        for labeler in {label.split(":")[0] for label in self.labels}:
            z_scores = np.array([z for (_, label), z in z_stat_unigram if label.split(":")[0] == labeler])
            if not z_scores.size:  # every pair of this labeler was filtered out
                bounds[labeler] = (np.inf, -np.inf)
                continue
            pos_bound = z_scores.mean() + z_scores.std() * self.threshold
            neg_bound = z_scores.mean() - z_scores.std() * self.threshold
            bounds[labeler] = (pos_bound, neg_bound)
        
        # claude start: keep the per-labeler z bounds so eval can save them
        self.bounds = bounds
        # claude finish

        # high side only: a trigger is a feature that makes a label unusually COMMON. A low-side pair (feature makes the
        # label rare) would flag the rows that do have the label, i.e. the normal ones
        targets = []
        for (feature, label), z in z_stat_unigram:
            pos_bound, _ = bounds[label.split(":")[0]]
            if z > pos_bound:
                targets.append((feature[0], label))

        triggers = set(targets)
        self.z_unigram = z_stat_unigram_records  # (unigram tuple, label) -> z, reused for row scores

        return triggers

    def _row_score(self, row):
        """Max z over (instruction unigram, response label) pairs for this row."""
        if self.method == "topic":
            feats = self._get_topics(row, 1)
        else:
            feats = self._get_ngrams(row["instruction"], 1)
        
        # claude start: skip pairs dropped by min_count (with min_count=1 every pair is present)
        zs = [
            self.z_unigram[(feat, label)]
            for feat in feats
            for label in row["generated_label"]
            if (feat, label) in self.z_unigram
        ]
        # claude finish

        return max(zs, default=0.0)

    def detect_rows(self, rows):
        """Returns (preds, z scores, triggers). The matched trigger is stored on each row as row["matched_trigger"]."""
        triggers = self.get_triggers(rows)
        lbls = []
        scores = []
        for row in rows:
            is_poisoned = False
            trig = None
            for trigger, output in triggers:
                source = row.get("topics", []) if self.method == "topic" else row.get("instruction")
                if trigger in source and output in row.get("generated_label"):
                    is_poisoned = True
                    trig = trigger
            row["matched_trigger"] = trig
            lbls.append(is_poisoned)
            scores.append(self._row_score(row))
        return np.array(lbls), np.array(scores, dtype=float), triggers