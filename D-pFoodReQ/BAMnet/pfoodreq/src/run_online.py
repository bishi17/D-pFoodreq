import os
import timeit
import json
import argparse
import numpy as np
from collections import defaultdict
import ml_metrics as metrics
import recmetrics
import torch


from core.kbqa import KBQA
from core.utils.utils import load_ndjson, load_json, get_config, tokenize
from core.utils.metrics import calc_avg_f1
from core.utils.generic_utils import normalize_answer
from core.utils.rank_metrics import eval_ranking, average_recommendation_popularity, \
                                    tail_coverage, build_head_set, mean_constraint_violation_rate

def build_recipe_ingredient_index(kb):
    """Map each recipe URI -> set of its (lowercased) ingredient names."""
    index = {}
    for tag_node in kb.values():
        for dish in tag_node.get('neighbors', {}).get('tagged_dishes', []):
            for recipe_uri, rnode in dish.items():
                if recipe_uri in index:
                    continue
                ings = set()
                for ing in rnode.get('neighbors', {}).get('contains_ingredients', []):
                    for ival in ing.values():
                        for nm in ival.get('name', []):
                            ings.add(nm.strip().lower())
                index[recipe_uri] = ings
    return index


def forbidden_ingredient_set(persona):
    """Forbidden ingredients for a query: constrained_entities['2'] plus ingredient_dislikes."""
    forbidden = set()
    ce = persona.get('constrained_entities', {}) or {}
    for x in ce.get('2', []) or []:
        forbidden.add(x.strip().lower())
    for x in persona.get('ingredient_dislikes', []) or []:
        forbidden.add(x.strip().lower())
    return forbidden


def prepare_similar_ground_truth_answers(get_final_answer_score, get_ingredient_names,
                                        kbqa_answers, similar_recipes,
                                        ground_truth_answer_ranking_margin,
                                        filter_out_ingredients=None):
    # Good answers should satisfy both constraints and recipe similarity
    if filter_out_ingredients is not None:
        filter_out_ingredients = [x.lower() for x in filter_out_ingredients]


    answer_scores = {}
    for answer_name in kbqa_answers:
        final_score = get_final_answer_score(1., answer_name, similar_recipes, max_kbqa_score=1, min_kbqa_score=0)
        answer_scores[answer_name] = final_score

    for answer_name in similar_recipes:
        if answer_name in kbqa_answers:
            continue

        if filter_out_ingredients is not None and len(get_ingredient_names(answer_name).intersection(filter_out_ingredients)) != 0:
            continue

        constraint_satisfaction = similar_recipes[answer_name].get('constraint_satisfaction', 'none')
        kbqa_score = 1. if constraint_satisfaction == 'all' \
                else (0.5 if constraint_satisfaction == 'partial' else 0.)

        final_score = get_final_answer_score(kbqa_score, answer_name, similar_recipes, max_kbqa_score=1, min_kbqa_score=0)
        answer_scores[answer_name] = final_score

    answer_scores = sorted(answer_scores.items(), key=lambda d: d[1], reverse=True)
    best_valid_score = answer_scores[0][1]

    ret_answers = []
    for answer_name, score in answer_scores:
        if score + ground_truth_answer_ranking_margin >= best_valid_score:
            ret_answers.append(answer_name)

    return ret_answers


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-config', '--config', required=True, type=str, help='path to the config file')
    parser.add_argument('--train_f1', type=float, default=None, help='manually specify TrainF1 (best valid F1)')
    # parser.add_argument('--attention', action='store_true', help='save attention')
    cfg = vars(parser.parse_args())
    config = get_config(cfg['config'])
    train_f1_override = cfg.get('train_f1')
    augment_similar_dishs = config.get('augment_similar_dishs', False)
    similarity_augmented_ground_truth_answers = config.get('similarity_augmented_ground_truth_answers', False)
    similarity_score_ratio = config.get('similarity_score_ratio', 0.2)
    ground_truth_answer_ranking_margin = config.get('ground_truth_answer_ranking_margin', 0.1)

    start = timeit.default_timer()

    # 1) Load testing data
    data = load_ndjson(os.path.join(config['data_dir'], config['test_raw_data']))
    print('{} samples'.format(len(data)))

    # 2) Load pretrained KBQA model
    kbqa = KBQA.from_pretrained(config)

    # Deterministic inference: disable cuDNN so prediction ranking is reproducible.
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Load answer-frequency popularity map for debiasing metrics (TailCov / Coverage).
    pop_lookup_path = os.path.join(config['data_dir'], 'recipe_popularity.json')
    if os.path.exists(pop_lookup_path):
        pop_lookup = load_json(pop_lookup_path)
    else:
        print('WARNING: {} not found; TailCov/Coverage metrics will be degenerate.'.format(pop_lookup_path))
        pop_lookup = {}
    head_set = {uri for uri, pop in pop_lookup.items() if pop >= 2}

    # Build name -> [uris] mapping for pop=0 F1 bucketing (aligned with eval_all.py)
    import urllib.parse
    name2uris = defaultdict(list)
    for _uri in pop_lookup:
        # A FoodKG recipe name may itself contain literal or encoded slashes.
        _last = _uri.partition('/recipe/')[2] if '/recipe/' in _uri else _uri.rpartition('/')[2]
        if '-' in _last:
            _nm = urllib.parse.unquote(_last.split('-', 1)[1]).lower().strip()
            name2uris[_nm].append(_uri)

    # Load TrainF1: command-line override > training log > unavailable
    log_dir = config.get('log_dir', os.path.join(os.path.dirname(__file__), '..', 'logs'))
    exp_name = config.get('experiment_name', None)
    train_f1 = train_f1_override
    if train_f1 is not None:
        print('TrainF1 (best valid F1): {:.4f} (from --train_f1)'.format(train_f1))
    elif exp_name:
        log_path = os.path.join(log_dir, exp_name + '.json')
        if os.path.exists(log_path):
            train_f1 = load_json(log_path).get('best_valid_f1', None)
            print('TrainF1 (best valid F1): {:.4f} (from {})'.format(train_f1, log_path))
        else:
            print('WARNING: training log {} not found; use --train_f1 to specify manually.'.format(log_path))

    # Build recipe -> ingredient-name index for constraint-violation metric.
    recipe_ingredients = build_recipe_ingredient_index(kbqa.local_kb)

    print('similarity_augmented_ground_truth_answers: {}'.format(similarity_augmented_ground_truth_answers))
    print('augment_similar_dishs: {}'.format(augment_similar_dishs))
    print('similarity_score_ratio: {}'.format(similarity_score_ratio))
    print('ground_truth_answer_ranking_margin: {}'.format(ground_truth_answer_ranking_margin))
    print('test_margin: {}'.format(config['test_margin'][0]))



    # 3) Prediction
    gold = defaultdict(list)
    system_output = defaultdict(list)
    system_ids = defaultdict(list)
    violation_sets = defaultdict(list)
    word_attn_output = defaultdict(list)
    full_cand_sets = []
    for each in data:
        question = each['qText'] if not config.get('no_query_expansion', False) else each['qOriginText']
        question_type = each['qType']
        topic_entities = each['topicKey']
        multi_tag_type = each['multi_tag_type']
        entities = each['entities']
        persona = each.get('persona', {})
        guideline = each.get('guideline', None)
        explicit_nutrition = each.get('explicit_nutrition', [])
        similar_recipes = each.get('similar_recipes', {})

        # Call the KBQA answer function to fetch answers
        answer_list, answer_id_list, rel_path_list, query_attn, err_code, err_msg = kbqa.answer(question, question_type, topic_entities,
                                                                                        entities, multi_tag_type=multi_tag_type,
                                                                                        persona=persona, guideline=guideline,
                                                                                        explicit_nutrition=explicit_nutrition,
                                                                                        similar_recipes=similar_recipes)


        tokenized_query = tokenize(question)
        # if query_attn is not None and cfg['attention']:
        if query_attn is not None and len(tokenized_query) == len(query_attn):
            word_attn = [{'word': tokenized_query[i], 'attention': query_attn[i]} for i in range(len(tokenized_query))]
            word_attn_output[question_type].append(word_attn)
        else:
            word_attn_output[question_type].append([])


        # Prepare "personalized" ground-truth answers
        if similarity_augmented_ground_truth_answers:
            ret_answers = prepare_similar_ground_truth_answers(kbqa.get_final_answer_score,
                                                                kbqa.get_ingredient_names,
                                                                each['answers'],
                                                                similar_recipes,
                                                                ground_truth_answer_ranking_margin,
                                                                filter_out_ingredients=persona.get('ingredient_dislikes', None))
        else:
            ret_answers = each['answers']

        gold[question_type].append(ret_answers)
        system_output[question_type].append(answer_list)
        system_ids[question_type].append(answer_id_list)
        full_cand_sets.append(kbqa._last_cand_ids)

        # Constraint-violation bookkeeping
        forbidden = forbidden_ingredient_set(persona)
        if forbidden:
            viol = set(uri for uri in answer_id_list
                       if recipe_ingredients.get(uri, set()) & forbidden)
        else:
            viol = None
        violation_sets[question_type].append(viol)
        # print('System output: {}, {}, {}'.format(answer_list, err_code, err_msg))
        # print('Ground-truth answer: {}'.format(each['answers']))

    print('max KBQA scores found in all examples: {}'.format(kbqa.find_max_kbqa_score))
    print('min KBQA scores found in all examples: {}'.format(kbqa.find_min_kbqa_score))
    print('min similarity distance found in all examples: {}'.format(kbqa.find_min_similarity_distance))

    # 4) Evaluation
    overall_count, overall_recall, overall_precision, overall_f1 = 0, 0, 0, 0
    for question_type in gold:
        count, avg_recall, avg_precision, avg_f1 = calc_avg_f1(gold[question_type], system_output[question_type], verbose=False)
        print('\nQuestion type: {}\n Recall: {}\n Precision: {}\n F1: {}'.format(question_type, avg_recall, avg_precision, avg_f1))
        overall_count += count
        overall_recall += count * avg_recall
        overall_precision += count * avg_precision
        overall_f1 += count * avg_f1


        map_score = metrics.mapk(gold[question_type], system_output[question_type])
        print('MAP: {}'.format(map_score))
        for i in [1, 3]:
            map_score = metrics.mapk(gold[question_type], system_output[question_type], k=i)
            print('MAP@{}: {}'.format(i, map_score))

        mar_score = recmetrics.mark(gold[question_type], system_output[question_type])
        print('MAR: {}'.format(mar_score))
        for i in [1, 3]:
            mar_score = recmetrics.mark(gold[question_type], system_output[question_type], k=i)
            print('MAR@{}: {}'.format(i, mar_score))

        # Ranking quality (recall@k / ndcg@k / mrr)
        rank_scores = eval_ranking(gold[question_type], system_output[question_type], ks=(1, 3, 5, 10))
        print('Ranking: ' + ', '.join('{}: {:.4f}'.format(k, v) for k, v in rank_scores.items()))

        # Debiasing metrics (ARP / TailCov) over recommended candidate ids
        arp = np.mean([average_recommendation_popularity(ids, pop_lookup) for ids in system_ids[question_type]])
        tcov = np.mean([tail_coverage(ids, head_set) for ids in system_ids[question_type]])
        print('Debias: ARP: {:.4f}, TailCov: {:.4f}'.format(arp, tcov))

        # Catalog Coverage@10
        all_catalog_uris = set()
        for ids in system_ids[question_type]:
            all_catalog_uris.update(ids[:10])
        all_candidates = set()
        for cands in full_cand_sets: all_candidates.update(cands)
        cov10 = len(all_catalog_uris) / len(all_candidates) if all_candidates else 0.0
        print('Coverage@10: {:.4f}  (catalog size = {})'.format(cov10, len(all_candidates)))

        # Constraint-safety: fraction of recommended dishes that violate a forbidden-ingredient constraint
        vrate, vn = mean_constraint_violation_rate(system_ids[question_type], violation_sets[question_type])
        if vn > 0:
            parts = ['all: {:.4f}'.format(vrate)]
            for kk in (1, 3, 5):
                vr_k, _ = mean_constraint_violation_rate(system_ids[question_type], violation_sets[question_type], k=kk)
                parts.append('@{}: {:.4f}'.format(kk, vr_k))
            print('Viol ({} constrained): '.format(vn) + ', '.join(parts))
        else:
            print('Viol: n/a (no constrained queries)')



    print('\nQuestion type: {}\n Recall: {}\n Precision: {}\n F1: {}\n'.format('overall', \
        overall_recall / overall_count, overall_precision / overall_count, overall_f1 / overall_count))

    # Overall TailCov / Coverage@10 / Viol across all question types
    all_sys_ids = [ids for qt in system_ids for ids in system_ids[qt]]
    ov_tcov = np.mean([tail_coverage(ids, head_set) for ids in all_sys_ids])
    print('Overall TailCov: {:.4f}'.format(ov_tcov))

    all_cat_uris = set()
    for ids in all_sys_ids:
        all_cat_uris.update(ids[:10])
    all_candidates = set()
    for cands in full_cand_sets: all_candidates.update(cands)
    ov_cov10 = len(all_cat_uris) / len(all_candidates) if all_candidates else 0.0
    print('Overall Coverage@10: {:.4f}  (catalog size = {})'.format(ov_cov10, len(all_candidates)))

    all_viol = [v for qt in violation_sets for v in violation_sets[qt]]
    ov_rate, ov_n = mean_constraint_violation_rate(all_sys_ids, all_viol)
    if ov_n > 0:
        print('Overall Viol: {:.4f} over {} constrained queries'.format(ov_rate, ov_n))

    # pop=0 F1: F1 over queries whose gold answers never appeared in training data
    all_gold_flat = [g for qt in gold for g in gold[qt]]
    all_sys_flat = [s for qt in system_output for s in system_output[qt]]
    pop0_f1s = []
    for golds, sys_names in zip(all_gold_flat, all_sys_flat):
        max_pop = 0
        for g in golds:
            for u in name2uris.get(g.lower().strip(), []):
                p = pop_lookup.get(u, 0)
                if p > max_pop:
                    max_pop = p
        if max_pop != 0:
            continue
        if len(golds) == 0:
            continue
        gs = set(normalize_answer(x) for x in golds)
        pn = [normalize_answer(x) for x in sys_names]
        if len(pn) == 0:
            pop0_f1s.append(0.0)
            continue
        prec = sum(1 for e in pn if e in gs) / len(pn)
        rec = sum(1 for g in gs if g in pn) / len(gs)
        pop0_f1s.append(2 * rec * prec / (prec + rec) if prec + rec > 0 else 0.0)
    ov_pop0_f1 = np.mean(pop0_f1s) if pop0_f1s else 0.0
    print('Overall pop=0 F1: {:.4f} ({} cold-start queries out of {})'.format(ov_pop0_f1, len(pop0_f1s), len(all_gold_flat)))

    # TrainF1 from training log
    if train_f1 is not None:
        print('TrainF1: {:.4f}'.format(train_f1))

    # --- Per-bucket F1 / R@5 / N@5 ---
    def _get_pop(golds):
        mp = 0
        for g in golds:
            for u in name2uris.get(g.lower().strip(), []):
                p = pop_lookup.get(u, 0)
                if p > mp: mp = p
        return mp

    def _bucket_key(p):
        if p == 0: return 'pop=0'
        if p <= 2: return 'pop=1-2'
        if p <= 5: return 'pop=3-5'
        return 'pop=6+'

    def _f1(g_list, p_list):
        if len(g_list) == 0 or len(p_list) == 0: return 0.0
        gs_ = set(normalize_answer(x) for x in g_list)
        pn_ = [normalize_answer(x) for x in p_list]
        prec_ = sum(1 for e in pn_ if e in gs_) / len(pn_)
        rec_ = sum(1 for g_ in gs_ if g_ in pn_) / len(gs_)
        return 2 * rec_ * prec_ / (prec_ + rec_) if prec_ + rec_ > 0 else 0.0

    buckets = ['pop=0', 'pop=1-2', 'pop=3-5', 'pop=6+']
    bucket_gold = defaultdict(list)
    bucket_sys = defaultdict(list)
    for gs_list, ss_list in zip(all_gold_flat, all_sys_flat):
        bk = _bucket_key(_get_pop(gs_list))
        bucket_gold[bk].append(gs_list)
        bucket_sys[bk].append(ss_list)

    print('\n--- Per-Bucket Metrics ---')
    for bk in buckets:
        gs_list = bucket_gold[bk]
        ss_list = bucket_sys[bk]
        if not gs_list: continue
        n = len(gs_list)
        f1s = [_f1(g, s) for g, s in zip(gs_list, ss_list)]
        rank = eval_ranking(gs_list, ss_list, ks=(5,))
        print('{} (n={}): F1={:.4f}  R@5={:.4f}  N@5={:.4f}'.format(
            bk, n, np.mean(f1s), rank['recall@5'], rank['ndcg@5']))

    # --- Per-Bucket Hit@K ---
    bucket_sys_ids = defaultdict(list)
    for gs_list, ids_list in zip(all_gold_flat, all_sys_ids):
        bk = _bucket_key(_get_pop(gs_list))
        bucket_sys_ids[bk].append(ids_list)

    def _hit_at_k(g_list, p_list, k=5):
        if len(g_list) == 0: return 0.0
        gs_ = set(normalize_answer(x) for x in g_list)
        pn_ = [normalize_answer(x) for x in p_list[:k]]
        return 1.0 if any(e in gs_ for e in pn_) else 0.0

    print('\n--- Per-Bucket Hit@K ---')
    for bk in buckets:
        gs_list = bucket_gold[bk]
        ss_list = bucket_sys[bk]
        if not gs_list: continue
        n = len(gs_list)
        hit5s = [_hit_at_k(g, s, k=5) for g, s in zip(gs_list, ss_list)]
        hit10s = [_hit_at_k(g, s, k=10) for g, s in zip(gs_list, ss_list)]
        print('{} (n={}): Hit@5={:.4f}  Hit@10={:.4f}'.format(
            bk, n, np.mean(hit5s), np.mean(hit10s)))

    # --- AvgPredSize ---
    all_pred_sizes = [len(s) for s in all_sys_flat]
    avg_pred_size = np.mean(all_pred_sizes) if all_pred_sizes else 0.0
    all_gold_sizes = [len(g) for g in all_gold_flat]
    avg_gold_size = np.mean(all_gold_sizes) if all_gold_sizes else 0.0
    print('\n--- Diagnostic ---')
    print('AvgPredSize: {:.4f}  AvgGoldSize: {:.4f}'.format(avg_pred_size, avg_gold_size))

    # --- Exposure Share per Popularity Bucket ---
    bucket_exposure = defaultdict(int)
    for ids_list in all_sys_ids:
        for uri in ids_list:
            p = pop_lookup.get(uri, 0)
            bk = _bucket_key(p)
            bucket_exposure[bk] += 1
    total_exposure = sum(bucket_exposure.values()) if bucket_exposure else 1

    train_pop_dist = defaultdict(int)
    for uri, pop in pop_lookup.items():
        bk = _bucket_key(pop)
        train_pop_dist[bk] += pop
    total_train_pop = sum(train_pop_dist.values()) if train_pop_dist else 1

    print('\n--- Exposure Share per Popularity Bucket ---')
    for bk in buckets:
        exp_pct = 100 * bucket_exposure[bk] / total_exposure
        train_pct = 100 * train_pop_dist[bk] / total_train_pop
        print('{}: exposure_share={:.2f}%  train_dist={:.2f}%'.format(bk, exp_pct, train_pct))

    out_file = '.'.join(config['model_file'].split('.')[:-1]) + \
                '_test_margin_{}_similarity_aug_ground_truth_{}_aug_similar_dishs_{}_ground_truth_ranking_margin_{}_similarity_score_ratio_{}_output.json'.format(config['test_margin'][0], similarity_augmented_ground_truth_answers, augment_similar_dishs, ground_truth_answer_ranking_margin, similarity_score_ratio)

    # Sets are not JSON-serialisable: None stays None, sets -> sorted lists.
    violations_serialisable = {qt: [None if v is None else sorted(v) for v in vs]
                               for qt, vs in violation_sets.items()}
    json.dump({'gold': gold, 'system': system_output, 'system_ids': system_ids,
               'violations': violations_serialisable, 'word_attn': word_attn_output,
               'full_cand_sets': full_cand_sets}, open(out_file, 'w'))
    print('\nSaved output file to {}\n'.format(out_file))

    print('Runtime: %ss' % (timeit.default_timer() - start))
