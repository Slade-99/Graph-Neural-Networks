"""
Heuristic link-prediction scorers for undirected graphs.
All functions take a networkx.Graph `G` and a list of candidate node-pair
edges `pairs` = [(u, v), ...], and return a numpy array of scores aligned
with `pairs`.

These are all "topology only" heuristics -> perfect fit for AS-733 which
has no real node/edge features.
"""

import numpy as np
import networkx as nx
from scipy import sparse
from scipy.sparse.linalg import eigs


# --------------------------------------------------------------------------
# Local similarity heuristics
# --------------------------------------------------------------------------

def common_neighbors(G, pairs):
    scores = np.zeros(len(pairs))
    for i, (u, v) in enumerate(pairs):
        if u in G and v in G:
            scores[i] = len(set(G[u]) & set(G[v]))
    return scores


def adamic_adar(G, pairs):
    scores = np.zeros(len(pairs))
    for i, (u, v) in enumerate(pairs):
        if u not in G or v not in G:
            continue
        common = set(G[u]) & set(G[v])
        s = 0.0
        for z in common:
            d = G.degree(z)
            if d > 1:  # log(1) = 0 -> avoid div by zero
                s += 1.0 / np.log(d)
        scores[i] = s
    return scores


def resource_allocation(G, pairs):
    scores = np.zeros(len(pairs))
    for i, (u, v) in enumerate(pairs):
        if u not in G or v not in G:
            continue
        common = set(G[u]) & set(G[v])
        s = 0.0
        for z in common:
            d = G.degree(z)
            if d > 0:
                s += 1.0 / d
        scores[i] = s
    return scores


def preferential_attachment(G, pairs):
    scores = np.zeros(len(pairs))
    for i, (u, v) in enumerate(pairs):
        du = G.degree(u) if u in G else 0
        dv = G.degree(v) if v in G else 0
        scores[i] = du * dv
    return scores


# --------------------------------------------------------------------------
# Global / path-based heuristics
# --------------------------------------------------------------------------

def _adjacency_and_index(G):
    """Return sparse adjacency matrix and a node->index mapping."""
    nodes = list(G.nodes())
    idx = {n: i for i, n in enumerate(nodes)}
    A = nx.to_scipy_sparse_array(G, nodelist=nodes, format='csr', dtype=np.float64)
    return A, idx


def katz_index(G, pairs, beta=None, beta_frac=0.9):
    """
    Katz index: sum_{l=1..inf} beta^l * (A^l)_{uv} = ((I - beta*A)^-1 - I)_{uv}

    beta must be < 1/lambda_max(A) for convergence. If beta is None we pick
    beta = beta_frac / lambda_max automatically (safe, commonly used choice
    e.g. beta_frac=0.9 as in the literature).
    """
    A, idx = _adjacency_and_index(G)
    n = A.shape[0]

    if beta is None:
        # largest eigenvalue (spectral radius) via power iteration on sparse A
        try:
            lam_max = abs(eigs(A, k=1, which='LM', return_eigenvectors=False)[0])
        except Exception:
            # fallback to dense for small graphs / eigs failure
            lam_max = max(abs(np.linalg.eigvals(A.toarray())))
        beta = beta_frac / lam_max

    I = sparse.identity(n, format='csc')
    # Katz = (I - beta*A)^-1 - I   (dense solve is fine up to a few thousand
    # nodes; for AS-733's ~7-8k nodes this is still tractable but can be slow.
    # For repeated eval, cache / downsample candidate pairs instead of
    # computing the full dense matrix if n is large.)
    M = (I - beta * A).tocsc()
    katz_mat = sparse.linalg.inv(M) - I

    scores = np.zeros(len(pairs))
    for i, (u, v) in enumerate(pairs):
        if u in idx and v in idx:
            scores[i] = katz_mat[idx[u], idx[v]]
    return scores


def local_path_index(G, pairs, beta=0.01):
    """
    Local Path index: A^2 + beta * A^3
    Cheaper approximation of Katz using only 2-3 hop paths.
    """
    A, idx = _adjacency_and_index(G)
    A2 = A @ A
    A3 = A2 @ A
    LP = A2 + beta * A3

    scores = np.zeros(len(pairs))
    for i, (u, v) in enumerate(pairs):
        if u in idx and v in idx:
            scores[i] = LP[idx[u], idx[v]]
    return scores


def personalized_pagerank(G, pairs, alpha=0.85, symmetrize=True):
    """
    Personalized PageRank score PPR(u -> v), run once per unique source node
    that appears in `pairs` (much cheaper than per-pair). If symmetrize=True,
    returns the average of PPR(u->v) and PPR(v->u), which is standard for
    undirected link prediction.
    """
    sources = set()
    for u, v in pairs:
        sources.add(u)
        if symmetrize:
            sources.add(v)

    ppr_vectors = {}
    for s in sources:
        if s not in G:
            ppr_vectors[s] = {}
            continue
        personalization = {n: 0.0 for n in G.nodes()}
        personalization[s] = 1.0
        try:
            ppr_vectors[s] = nx.pagerank(
                G, alpha=alpha, personalization=personalization, max_iter=200
            )
        except nx.PowerIterationFailedConvergence:
            ppr_vectors[s] = nx.pagerank(
                G, alpha=alpha, personalization=personalization, max_iter=500, tol=1e-4
            )

    scores = np.zeros(len(pairs))
    for i, (u, v) in enumerate(pairs):
        s_uv = ppr_vectors.get(u, {}).get(v, 0.0)
        if symmetrize:
            s_vu = ppr_vectors.get(v, {}).get(u, 0.0)
            scores[i] = 0.5 * (s_uv + s_vu)
        else:
            scores[i] = s_uv
    return scores


# --------------------------------------------------------------------------
# Registry so the eval script can loop over all heuristics generically
# --------------------------------------------------------------------------

HEURISTICS = {
    "CommonNeighbors": common_neighbors,
    "AdamicAdar": adamic_adar,
    "ResourceAllocation": resource_allocation,
    "PreferentialAttachment": preferential_attachment,
    #"Katz": katz_index,
    "LocalPath": local_path_index,
    #"PersonalizedPageRank": personalized_pagerank,
}