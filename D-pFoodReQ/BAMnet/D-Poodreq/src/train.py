import timeit
import argparse
import numpy as np

from core.bamnet.bamnet import BAMnetAgent
from core.build_data.utils import vectorize_data
from core.utils.utils import *
from core.config import *


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-config', '--config', required=True, type=str, help='path to the config file')
    parser.add_argument('--sample', action='store_true', help='flag: run on sample data')
    cfg = vars(parser.parse_args())
    opt = get_config(cfg['config'])
    opt['_config_file'] = cfg['config']
    print_config(opt)

    # Ensure data is built
    train_vec = load_json(os.path.join(opt['data_dir'], opt['train_data']))
    valid_vec = load_json(os.path.join(opt['data_dir'], opt['valid_data']))

    if cfg['sample']:
        train_vec = [x[:5] for x in train_vec]
        valid_vec = [x[:5] for x in valid_vec]



    vocab2id = load_json(os.path.join(opt['data_dir'], 'vocab2id.json'))

    train_queries, train_raw_queries, train_query_mentions, train_query_marks, train_memories, _, train_gold_ans_inds, _, _, _ = train_vec
    train_queries, train_query_words, train_query_marks, train_query_lengths, train_memories, _ = vectorize_data(train_queries, train_query_mentions, train_query_marks, \
                                        train_memories, max_query_size=opt['query_size'], \
                                        max_ans_path_bow_size=opt['ans_path_bow_size'], \
                                        vocab2id=vocab2id)

    valid_queries, valid_raw_queries, valid_query_mentions, valid_query_marks, valid_memories, valid_cand_labels, valid_gold_ans_inds, valid_gold_ans_labels, _, _ = valid_vec
    valid_queries, valid_query_words, valid_query_marks, valid_query_lengths, valid_memories, _ = vectorize_data(valid_queries, valid_query_mentions, valid_query_marks, \
                                        valid_memories, max_query_size=opt['query_size'], \
                                        max_ans_path_bow_size=opt['ans_path_bow_size'], \
                                        vocab2id=vocab2id)


#--------------------------------------------------------------------------------------------
    # Answer-frequency popularity (gold-answer counts from TRAINING data only).
    # Built once, saved, and reused for valid/test/inference to avoid leakage.
    train_cand_ids = train_vec[9]
    valid_cand_ids = valid_vec[9]
    # The eval-time popularity (recipe_popularity.json) is ALWAYS answer-frequency,
    # so ARP/tail metrics in run_online.py measure the true long-tail regardless of
    # which signal the model was trained on.
    freq_pop = build_answer_popularity(train_cand_ids, train_gold_ans_inds)
    pop_lookup_path = os.path.join(opt['data_dir'], 'recipe_popularity.json')
    dump_json(freq_pop, pop_lookup_path)
    print('Saved answer-frequency popularity ({} recipes) to {}'.format(len(freq_pop), pop_lookup_path))
    # The TRAINING memory feature follows popularity_mode: 'freq' (real) or
    # 'degree' (degenerate KG node degree, ablation that cripples IPS + do(P=0)).
    popularity_mode = opt.get('popularity_mode', 'freq')
    if popularity_mode == 'degree':
        kb = load_ndjson(opt['kb_path'], return_type='dict')
        train_pop = build_degree_popularity(kb, train_cand_ids + valid_cand_ids)
        print('[ Ablation ] Using degenerate KG node-degree popularity for training.')
    else:
        train_pop = freq_pop
    train_memories = compute_popularity_features(train_pop, train_cand_ids, train_memories)
    valid_memories = compute_popularity_features(train_pop, valid_cand_ids, valid_memories)


    
    start = timeit.default_timer()

    model_name = opt.get('model_name', 'bamnet')
    if model_name != 'bamnet':
        raise RuntimeError('Unsupported model_name: {}'.format(model_name))
    Agent = BAMnetAgent

    model = Agent(opt, STOPWORDS, vocab2id)
    seed = opt.get('seed', 1234)
    model.train([train_memories, train_queries, train_query_words, train_raw_queries, train_query_mentions, train_query_marks, train_query_lengths], train_gold_ans_inds, \
        [valid_memories, valid_queries, valid_query_words, valid_raw_queries, valid_query_mentions, valid_query_marks, valid_query_lengths], \
        valid_gold_ans_inds, valid_cand_labels, valid_gold_ans_labels, seed=seed)

    print('Runtime: %ss' % (timeit.default_timer() - start))
