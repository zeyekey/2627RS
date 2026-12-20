"""Ranking baselines for RQ2 (H&M next-week purchase).

Unobserved user–item pairs are treated as unknown, not as negatives
(implicit feedback under MNAR). See model modules for the same note.
"""

from src.models.base import Recommender
from src.models.matrix_factorization import ALSRecommender, BPRRecommender
from src.models.popularity import PopularityRecommender
from src.models.repurchase import RepurchaseRecommender
from src.models.vbpr import VBPRRecommender

MODEL_REGISTRY: dict[str, type[Recommender]] = {
    "popularity": PopularityRecommender,
    "repurchase": RepurchaseRecommender,
    "als": ALSRecommender,
    "bpr": BPRRecommender,
    "vbpr": VBPRRecommender,
}

__all__ = [
    "ALSRecommender",
    "BPRRecommender",
    "MODEL_REGISTRY",
    "PopularityRecommender",
    "Recommender",
    "RepurchaseRecommender",
    "VBPRRecommender",
]
