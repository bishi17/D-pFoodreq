import numpy as np

from .generic_utils import normalize_answer


def _norm_set(items):
    return set(normalize_answer(x) for x in items)


def _norm_list(items):
    return [normalize_answer(x) for x in items]


def recall_at_k(gold_list, ranked_list, k):
    if len(gold_list) == 0:
        return 0.0
    gold = _norm_set(gold_list)
    topk = _norm_list(ranked_list[:k])
    hit = sum(1 for g in gold if g in topk)
    return hit / len(gold)


def ndcg_at_k(gold_list, ranked_list, k):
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
    if len(gold_list) == 0:
        return 0.0
    gold = _norm_set(gold_list)
    for i, ans in enumerate(_norm_list(ranked_list)):
        if ans in gold:
            return 1.0 / (i + 1)
    return 0.0


def average_recommendation_popularity(ranked_ids, pop_lookup, k=None):
    ids = ranked_ids[:k] if k is not None else ranked_ids
    pops = [pop_lookup.get(uri, 0.0) for uri in ids]
    return float(np.mean(pops)) if pops else 0.0


def tail_coverage(ranked_ids, head_id_set, k=None):
    ids = ranked_ids[:k] if k is not None else ranked_ids
    if not ids:
        return 0.0
    hit = sum(1 for uri in ids if uri not in head_id_set)
    return hit / len(ids)


def constraint_violation_rate(ranked_ids, violation_id_set, k=None):
    ids = ranked_ids[:k] if k is not None else ranked_ids
    if not ids or not violation_id_set:
        return 0.0
    bad = sum(1 for uri in ids if uri in violation_id_set)
    return bad / len(ids)


def mean_constraint_violation_rate(ranked_lists, violation_sets, k=None):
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
    if not pop_lookup:
        return set()
    ordered = sorted(pop_lookup.items(), key=lambda kv: kv[1], reverse=True)
    cutoff = int(round(len(ordered) * head_ratio))
    if cutoff == 0:
        return set()
    boundary_pop = ordered[cutoff - 1][1]
    head_uris = {uri for uri, pop in ordered if pop >= boundary_pop}
    return head_uris
