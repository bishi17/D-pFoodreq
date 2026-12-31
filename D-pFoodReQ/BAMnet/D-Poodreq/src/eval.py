import json
import argparse
import random
import os
from collections import defaultdict
import numpy as np
import ml_metrics as metrics
import recmetrics
from core.utils.metrics import calc_f1, calc_avg_f1
from core.utils.rank_metrics import eval_ranking, average_recommendation_popularity, tail_coverage, build_head_set, mean_constraint_violation_rate
from core.utils.utils import load_ndjson, load_json


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--input', required=True, type=str, help='path to the input file')
    parser.add_argument('-o', '--output', type=str, help='path to the output file')
    parser.add_argument('-s', '--sample', type=int, help='sample')
    parser.add_argument('-t', '--threshold', default=0.3, type=float, help='threshold')
    parser.add_argument('-d', '--data', type=str, help='path to the data file')
    parser.add_argument('--data_dir', type=str, help='path to the data directory (for recipe_popularity.json)')
    opt = vars(parser.parse_args())


    results = json.load(open(opt['input'], 'r'))
    all_gold = results['gold']
    all_system_output = results['system']
    all_word_attn = results['word_attn']
    all_system_ids = results.get('system_ids', None)
    all_violations = results.get('violations', None)

    # Eq. (18): use the same test-wide candidate union as run_online.py.
    full_cand_sets = results.get('full_cand_sets')
    catalog_size = None
    if (isinstance(full_cand_sets, list)
            and len(full_cand_sets) == sum(len(rows) for rows in all_gold.values())
            and all(isinstance(row, list) for row in full_cand_sets)):
        catalog_size = len({uri for row in full_cand_sets for uri in row})

    # Popularity is needed for the frequency metrics, not for Coverage@10.
    head_set = set()
    if opt.get('data_dir'):
        pop_path = os.path.join(opt['data_dir'], 'recipe_popularity.json')
    else:
        pop_path = os.path.join(os.path.dirname(opt['input']), '..', '..', 'data', 'kbqa', 'recipe_popularity.json')
    if os.path.exists(pop_path):
        pop_lookup = load_json(pop_path)
        head_set = build_head_set(pop_lookup, head_ratio=0.2)
    else:
        pop_lookup = {}

    if opt['output']:
        outf = open(opt['output'], 'w')
        data = load_ndjson(opt['data'])


    count = 0
    for question_type in all_gold:
        gold = all_gold[question_type]
        system_output = all_system_output[question_type]
        word_attn = all_word_attn.get(question_type, [])

        inds = list(range(len(gold)))
        if opt['sample']:
            random.shuffle(inds)
        for i in inds:
            recall, precision, f1 = calc_f1(gold[i], system_output[i])
            if opt['output'] and f1 < float(opt['threshold']):
                each = data[i]
                question = each['qText']
                persona = each.get('persona', {})
                guideline = each.get('guideline', {})

                outf.write('qID: {}, question: {}, persona: {}, guideline: {}, pred_answer: {}, gold_answer: {}, word_attn: {}, f1: {}\n'.format(i, question, persona, guideline, system_output[i], gold[i], word_attn[i], f1))
                count += 1

                if opt['sample'] and count == int(opt['sample']):
                    break

        map_score = metrics.mapk(gold, system_output)
        print('MAP: {}'.format(map_score))
        for i in [1, 3]:
            map_score = metrics.mapk(gold, system_output, k=i)
            print('MAP@{}: {}'.format(i, map_score))

        mar_score = recmetrics.mark(gold, system_output)
        print('MAR: {}'.format(mar_score))
        for i in [1, 3]:
            mar_score = recmetrics.mark(gold, system_output, k=i)
            print('MAR@{}: {}'.format(i, mar_score))

        # Ranking quality (recall@k / ndcg@k / mrr)
        rank_scores = eval_ranking(gold, system_output, ks=(1, 3, 5, 10))
        print('Ranking: ' + ', '.join('{}: {:.4f}'.format(k, v) for k, v in rank_scores.items()))

        # Debiasing / diversity metrics (only if system_ids are present in the saved output)
        if all_system_ids is not None and question_type in all_system_ids:
            sys_ids = all_system_ids[question_type]
            arp = np.mean([average_recommendation_popularity(ids, pop_lookup) for ids in sys_ids])
            tcov = np.mean([tail_coverage(ids, head_set) for ids in sys_ids])
            print('Debias: ARP: {:.4f}, TailCov: {:.4f}'.format(arp, tcov))

            all_cat_uris = set()
            for ids in sys_ids:
                all_cat_uris.update(ids[:10])
            if catalog_size is None:
                print('Coverage@10: N/A (missing or incomplete full_cand_sets)')
            else:
                cov10 = len(all_cat_uris) / catalog_size if catalog_size else 0.0
                print('Coverage@10: {:.4f}'.format(cov10))

            if all_violations is not None and question_type in all_violations:
                vrate, vn = mean_constraint_violation_rate(sys_ids, all_violations[question_type])
                if vn > 0:
                    parts = ['all: {:.4f}'.format(vrate)]
                    for kk in (1, 3, 5):
                        vr_k, _ = mean_constraint_violation_rate(sys_ids, all_violations[question_type], k=kk)
                        parts.append('@{}: {:.4f}'.format(kk, vr_k))
                    print('Viol ({} constrained): '.format(vn) + ', '.join(parts))

        count, avg_recall, avg_precision, avg_f1 = calc_avg_f1(gold, system_output, verbose=False)
        print('\nQuestion type: {}\n Recall: {}\n Precision: {}\n F1: {}'.format(question_type, avg_recall, avg_precision, avg_f1))

    # Overall debiasing / diversity metrics across all question types
    if all_system_ids is not None:
        all_ids = [ids for qt in all_system_ids for ids in all_system_ids[qt]]
        ov_arp = np.mean([average_recommendation_popularity(ids, pop_lookup) for ids in all_ids])
        ov_tcov = np.mean([tail_coverage(ids, head_set) for ids in all_ids])
        print('\nOverall ARP: {:.4f}, Overall TailCov: {:.4f}'.format(ov_arp, ov_tcov))

        all_cat = set()
        for ids in all_ids:
            all_cat.update(ids[:10])
        if catalog_size is None:
            print('Overall Coverage@10: N/A (missing or incomplete full_cand_sets)')
        else:
            ov_cov10 = len(all_cat) / catalog_size if catalog_size else 0.0
            print('Overall Coverage@10: {:.4f}'.format(ov_cov10))

        if all_violations is not None:
            all_v = [v for qt in all_violations for v in all_violations[qt]]
            ov_rate, ov_n = mean_constraint_violation_rate(all_ids, all_v)
            if ov_n > 0:
                print('Overall Viol: {:.4f} over {} constrained queries'.format(ov_rate, ov_n))

        # pop=0 F1: cold-start queries whose gold answers never appeared in training
        import urllib.parse
        all_gold_flat = [g for qt in all_gold for g in all_gold[qt]]
        all_sys_flat = [s for qt in all_system_output for s in all_system_output[qt]]
        name2uris = defaultdict(list)
        for _uri in pop_lookup:
            # A FoodKG recipe name may itself contain literal or encoded slashes.
            _last = _uri.partition('/recipe/')[2] if '/recipe/' in _uri else _uri.rpartition('/')[2]
            if '-' in _last:
                _nm = urllib.parse.unquote(_last.split('-', 1)[1]).lower().strip()
                name2uris[_nm].append(_uri)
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
            gs = set(x.lower().strip() for x in golds)
            pn = [x.lower().strip() for x in sys_names]
            if len(pn) == 0:
                pop0_f1s.append(0.0)
                continue
            prec = sum(1 for e in pn if e in gs) / len(pn)
            rec = sum(1 for g in gs if g in pn) / len(gs)
            pop0_f1s.append(2 * rec * prec / (prec + rec) if prec + rec > 0 else 0.0)
        ov_pop0_f1 = np.mean(pop0_f1s) if pop0_f1s else 0.0
        print('Overall pop=0 F1: {:.4f} ({} cold-start queries out of {})'.format(ov_pop0_f1, len(pop0_f1s), len(all_gold_flat)))

    # TrainF1 from training logs (supports all models: bamnet, pbow, pmatchnn, etc.)
    if pop_lookup:
        log_dir = os.path.join(os.path.dirname(pop_path), '..', '..', 'logs')
        if os.path.isdir(log_dir):
            for log_file in sorted(os.listdir(log_dir)):
                if log_file.endswith('.json'):
                    log_path = os.path.join(log_dir, log_file)
                    try:
                        log_data = load_json(log_path)
                        tf1 = log_data.get('best_valid_f1', None)
                        exp_name = log_data.get('experiment', log_file.replace('.json', ''))
                        if tf1 is not None:
                            print('TrainF1 ({}): {:.4f}'.format(exp_name, tf1))
                    except Exception:
                        pass

    # --- Per-Bucket Hit@K ---
    if all_system_ids is not None:
        all_gold_flat = [g for qt in all_gold for g in all_gold[qt]]
        all_sys_flat = [s for qt in all_system_output for s in all_system_output[qt]]
        all_ids_flat = [ids for qt in all_system_ids for ids in all_system_ids[qt]]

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

        buckets = ['pop=0', 'pop=1-2', 'pop=3-5', 'pop=6+']

        def _hit_at_k(g_list, p_list, k=5):
            if len(g_list) == 0: return 0.0
            gs_ = set(x.lower().strip() for x in g_list)
            pn_ = [x.lower().strip() for x in p_list[:k]]
            return 1.0 if any(e in gs_ for e in pn_) else 0.0

        bucket_gold = defaultdict(list)
        bucket_sys = defaultdict(list)
        bucket_ids = defaultdict(list)
        for gs_list, ss_list, ids_list in zip(all_gold_flat, all_sys_flat, all_ids_flat):
            bk = _bucket_key(_get_pop(gs_list))
            bucket_gold[bk].append(gs_list)
            bucket_sys[bk].append(ss_list)
            bucket_ids[bk].append(ids_list)

        print('\n--- Per-Bucket Hit@K ---')
        for bk in buckets:
            if not bucket_gold[bk]: continue
            n = len(bucket_gold[bk])
            hit5s = [_hit_at_k(g, s, k=5) for g, s in zip(bucket_gold[bk], bucket_sys[bk])]
            hit10s = [_hit_at_k(g, s, k=10) for g, s in zip(bucket_gold[bk], bucket_sys[bk])]
            print('{} (n={}): Hit@5={:.4f}  Hit@10={:.4f}'.format(
                bk, n, np.mean(hit5s), np.mean(hit10s)))

        # --- AvgPredSize ---
        all_pred_sizes = [len(s) for s in all_sys_flat]
        avg_pred_size = np.mean(all_pred_sizes) if all_pred_sizes else 0.0
        all_gold_sizes = [len(g) for g in all_gold_flat]
        avg_gold_size = np.mean(all_gold_sizes) if all_gold_sizes else 0.0
        print('\nAvgPredSize: {:.4f}  AvgGoldSize: {:.4f}'.format(avg_pred_size, avg_gold_size))

        # --- Exposure Share per Popularity Bucket ---
        bucket_exposure = defaultdict(int)
        for ids_list in all_ids_flat:
            for uri in ids_list:
                p = pop_lookup.get(uri, 0)
                bk = _bucket_key(p)
                bucket_exposure[bk] += 1
        total_exposure = sum(bucket_exposure.values()) or 1

        train_pop_dist = defaultdict(int)
        for uri, pop in pop_lookup.items():
            bk = _bucket_key(pop)
            train_pop_dist[bk] += pop
        total_train_pop = sum(train_pop_dist.values()) or 1

        print('\n--- Exposure Share per Popularity Bucket ---')
        for bk in buckets:
            exp_pct = 100 * bucket_exposure[bk] / total_exposure
            train_pct = 100 * train_pop_dist[bk] / total_train_pop
            print('{}: exposure_share={:.2f}%  train_dist={:.2f}%'.format(bk, exp_pct, train_pct))

    if opt['output']:
        print('Saved sampled *underperforming* examples to {}'.format(opt['output']))
