'''
Ranking and debiasing evaluation metrics for personalized food recommendation.

These metrics complement the F1/MAP/MAR scores used by the original PFoodReq
evaluation.  They operate on the *ranked* system output (a list of predicted
answer names ordered by descending model score) and an unordered set of gold
answers, so they can be computed directly from the output of run_online.py /
eval.py without touching the model.

Two families are provided:
  * Ranking quality   : recall@k, ndcg@k, mrr
  * Popularity debias : average recommendation popularity (ARP), tail coverage

All answer-name comparisons go through `normalize_answer` so they stay
consistent with calc_f1 in metrics.py.
'''
import numpy as np

from .generic_utils import normalize_answer


def _norm_set(items):
    return set(normalize_answer(x) for x in items)


def _norm_list(items):
    return [normalize_answer(x) for x in items]


def recall_at_k(gold_list, ranked_list, k):
    """Fraction of gold answers retrieved within the top-k predictions."""
    if len(gold_list) == 0:
        return 0.0
    gold = _norm_set(gold_list)
    topk = _norm_list(ranked_list[:k])
    hit = sum(1 for g in gold if g in topk)
    return hit / len(gold)


def ndcg_at_k(gold_list, ranked_list, k):
    """Normalized Discounted Cumulative Gain with binary relevance."""
    if len(gold_list) == 0:
        return 0.0
    gold = _norm_set(gold_list)
    topk = _norm_list(ranked_list[:k])

    dcg = 0.0
    for i, ans in enumerate(topk):
        if ans in gold:
            dcg += 1.0 / np.log2(i + 2)

    ideal_hits = min(len(gold), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def mrr(gold_list, ranked_list):
    """Reciprocal rank of the first relevant prediction."""
    if len(gold_list) == 0:
        return 0.0
    gold = _norm_set(gold_list)
    for i, ans in enumerate(_norm_list(ranked_list)):
        if ans in gold:
            return 1.0 / (i + 1)
    return 0.0


def average_recommendation_popularity(ranked_ids, pop_lookup, k=None):
    """Average popularity (KG node degree) of the recommended items.

    Higher ARP means the model favours popular recipes.  A debiased model is
    expected to lower ARP without hurting ranking quality.

    Args:
        ranked_ids: list of candidate URIs ordered by score.
        pop_lookup: dict uri -> popularity (e.g. KG node degree).
        k:          if given, restrict to the top-k recommendations.
    """
    ids = ranked_ids[:k] if k is not None else ranked_ids
    pops = [pop_lookup.get(uri, 0.0) for uri in ids]
    return float(np.mean(pops)) if pops else 0.0


def tail_coverage(ranked_ids, head_id_set, k=None):
    """Fraction of recommended items that fall in the long tail.

    An item is "tail" iff it is NOT in the popular head set. This way items
    unknown to the popularity map (never a gold answer in training, i.e.
    popularity 0) correctly count as tail, instead of being silently dropped.
    """
    ids = ranked_ids[:k] if k is not None else ranked_ids
    if not ids:
        return 0.0
    hit = sum(1 for uri in ids if uri not in head_id_set)
    return hit / len(ids)


def constraint_violation_rate(ranked_ids, violation_id_set, k=None):
    """Fraction of recommended items that violate the user's dietary constraint.

    This is the safety counterpart to ranking quality: a constraint-aware model
    should recommend few or no constraint-violating dishes.

    Args:
        ranked_ids:       list of candidate URIs ordered by score.
        violation_id_set: set of candidate URIs that violate this query's
                          constraint (e.g. dishes containing a forbidden
                          ingredient). Empty/None => nothing to violate.
        k:                if given, restrict to the top-k recommendations.

    Returns:
        violation fraction in [0, 1].
    """
    ids = ranked_ids[:k] if k is not None else ranked_ids
    if not ids or not violation_id_set:
        return 0.0
    bad = sum(1 for uri in ids if uri in violation_id_set)
    return bad / len(ids)


def mean_constraint_violation_rate(ranked_lists, violation_sets, k=None):
    """Average constraint_violation_rate over queries that carry a constraint.

    Args:
        ranked_lists:   list of ranked candidate-id lists, one per query.
        violation_sets: list of violating-id sets, one per query. A None entry
                        marks a query without any constraint and is skipped.
        k:              optional top-k cutoff.

    Returns:
        (rate, num_constrained_queries). rate is 0.0 if none are constrained.
    """
    assert len(ranked_lists) == len(violation_sets)
    total = 0.0
    n = 0
    for ranked, viol in zip(ranked_lists, violation_sets):
        if viol is None:
            continue
        total += constraint_violation_rate(ranked, viol, k=k)
        n += 1
    return (total / n if n else 0.0), n


def eval_ranking(gold_lists, ranked_lists, ks=(1, 3, 5, 10)):
    """Aggregate ranking metrics over a set of questions.

    Args:
        gold_lists:   list of gold-answer lists, one per question.
        ranked_lists: list of ranked prediction lists, one per question.
        ks:           cutoffs for recall@k / ndcg@k.

    Returns:
        dict metric_name -> averaged score.
    """
    assert len(gold_lists) == len(ranked_lists)
    n = len(gold_lists)
    out = {'mrr': 0.0}
    for k in ks:
        out['recall@{}'.format(k)] = 0.0
        out['ndcg@{}'.format(k)] = 0.0

    if n == 0:
        return out

    for gold, ranked in zip(gold_lists, ranked_lists):
        out['mrr'] += mrr(gold, ranked)
        for k in ks:
            out['recall@{}'.format(k)] += recall_at_k(gold, ranked, k)
            out['ndcg@{}'.format(k)] += ndcg_at_k(gold, ranked, k)

    for key in out:
        out[key] /= n
    return out


def build_head_set(pop_lookup, head_ratio=0.2):
    """Return the set of the most popular ("head") item ids.

    Items are sorted by popularity descending; the top `head_ratio` fraction is
    the head. Everything else — including items absent from `pop_lookup`
    (popularity 0) — is the long tail (see `tail_coverage`).
    """
    if not pop_lookup:
        return set()
    ordered = sorted(pop_lookup.items(), key=lambda kv: kv[1], reverse=True)
    cutoff = int(round(len(ordered) * head_ratio))
    if cutoff == 0:
        return set()
    boundary_pop = ordered[cutoff - 1][1]
    head_uris = {uri for uri, pop in ordered if pop >= boundary_pop}
    return head_uris
