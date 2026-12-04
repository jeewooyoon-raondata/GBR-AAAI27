"""Personalized PageRank via sparse power iteration (scipy).

PropRAG runs PPR twice (exploratory + exploitative) on the proposition graph.
We use the standard random-walk-with-restart formulation:

    r = (1 - alpha) * P^T r + alpha * s

where ``alpha`` is the restart (teleport) probability toward the personalization
vector ``s``, and ``P`` is the row-normalised transition matrix of the (weighted,
undirected) adjacency ``A``.

NOTE on the "damping factor" terminology. The paper states a *high* damping
factor (0.75) "facilitates broader traversal" in stage 1 and a *low* one (0.45)
"intensifies focus" in stage 2. Broader traversal == walk further from the seeds
== *smaller* restart probability. So we treat the paper's ``damping`` as the
walk-continuation probability and use restart ``alpha = 1 - damping`` (0.25 in
stage 1, 0.55 in stage 2). This matches the described behaviour and the classic
PageRank damping convention; revisit if the reference code differs.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def normalize_transition(adj: sp.csr_matrix) -> sp.csr_matrix:
    """Row-normalised walk matrix P with P[i,j] = A[i,j]/deg(i); the iteration applies
    P^T (which is column-stochastic, and equals A·D^-1 for undirected/symmetric A)."""
    adj = adj.tocsr().astype(np.float64)
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
    D_inv = sp.diags(inv)
    # row-normalised walk matrix; we apply P^T during iteration
    return (D_inv @ adj).tocsr()


def personalized_pagerank(adj: sp.csr_matrix, seeds: dict[int, float],
                          damping: float = 0.5, max_iter: int = 100,
                          tol: float = 1e-6, P: sp.csr_matrix | None = None) -> np.ndarray:
    """Return the stationary PPR vector over ``adj.shape[0]`` nodes.

    ``seeds``   : {node_index: weight}, weights need not be normalised.
    ``damping`` : walk-continuation probability (paper's damping); restart = 1-damping.
    ``P``       : optional precomputed row-normalised transition (reuse across queries).
    """
    n = adj.shape[0]
    s = np.zeros(n, dtype=np.float64)
    for idx, w in seeds.items():
        s[idx] += w
    total = s.sum()
    if total <= 0:
        return np.zeros(n, dtype=np.float64)
    s /= total

    if P is None:
        P = normalize_transition(adj)
    Pt = P.T.tocsr()

    alpha = 1.0 - damping          # restart probability
    r = s.copy()
    for _ in range(max_iter):
        r_next = (1.0 - alpha) * (Pt @ r) + alpha * s
        if np.abs(r_next - r).sum() < tol:
            r = r_next
            break
        r = r_next
    return r


def ppr_igraph(g, reset, damping: float):
    """Personalized PageRank via igraph prpack (shared by graph-RAG retrievers).

    ``g``       : igraph.Graph (undirected, edge attribute 'weight').
    ``reset``   : personalization vector (len == g.vcount()); negatives clipped to 0.
    ``damping`` : igraph damping (probability of following edges); restart = 1-damping.
    """
    r = np.asarray(reset, dtype=float)
    r[np.isnan(r) | (r < 0)] = 0.0          # sanitize NaN/negatives (HippoRAG2 run_ppr parity)
    if r.sum() <= 0:
        return np.zeros(g.vcount())
    scores = g.personalized_pagerank(damping=damping, directed=False,
                                     weights="weight", reset=r.tolist(),
                                     implementation="prpack")
    return np.asarray(scores)
