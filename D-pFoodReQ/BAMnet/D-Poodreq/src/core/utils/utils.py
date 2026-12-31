'''
Created on Sep, 2017

@author: hugo

'''
import os
import re
import math
import yaml
import gzip
import json
import string
import numpy as np
from nltk.tokenize import wordpunct_tokenize, word_tokenize


tokenize = lambda s: word_tokenize(re.sub('[%s]' % re.escape('\\-/'), ' ', s))


def build_answer_popularity(cand_ids, gold_ans_inds):
    """Build a global recipe -> popularity map from training gold answers.

    Popularity is defined as how often a recipe appears as a *gold* answer
    across the training set — the standard popularity-bias signal in the
    recommendation-debiasing literature (a genuine long-tail / power-law
    distribution), as opposed to a KG-structural node degree.

    IMPORTANT: build this from the TRAINING split only and reuse the same
    map for valid/test/inference, so the popularity prior does not leak the
    evaluation distribution.

    Args:
        cand_ids:       list of lists  candidate URIs per training sample.
        gold_ans_inds:  list of lists  indices into cand_ids[i] marking the
                        gold answers for sample i.

    Returns:
        dict  {recipe_uri: gold-answer frequency (float)}.
    """
    freq = {}
    for cands, gold_inds in zip(cand_ids, gold_ans_inds):
        for j in gold_inds:
            uri = cands[j]
            freq[uri] = freq.get(uri, 0.0) + 1.0
    return freq


def build_degree_popularity(kb, cand_ids):
    """Degenerate KG node-degree popularity — ABLATION ONLY (reproduces the
    original paper's signal).

    Popularity is taken as the candidate's KG node degree
    `len(kb[uri]['neighbors'])`.  Recipe URIs are not top-level KB keys, so this
    lookup is near-degenerate (mostly 0 / constant), which is exactly why the
    original popularity signal turned IPS and the do(P=0) head into no-ops.
    Use `build_answer_popularity` for the real (answer-frequency) signal.

    Args:
        kb:       dict  KB loaded with return_type='dict' ({uri -> node}).
        cand_ids: list of lists  candidate URIs per sample.

    Returns:
        dict  {recipe_uri: KG node degree (float)}.
    """
    pop = {}
    for cands in cand_ids:
        for uri in cands:
            if uri not in pop:
                pop[uri] = float(len(kb.get(uri, {}).get('neighbors', {})))
    return pop


def compute_popularity_features(pop_lookup, cand_ids, memories):
    """Append answer-frequency popularity features to each sample's memory.

    For every candidate URI we look up its global popularity (gold-answer
    frequency from `build_answer_popularity`) and normalise by the per-sample
    maximum so the feature stays in [0, 1] — matching how the IPS reweighting
    and the do(P=0) causal head consume it.

    Log smoothing is intentionally omitted — a sharper popularity signal
    creates stronger adversarial pressure during training, which complements
    the do(P=0) counterfactual intervention at inference.

    Args:
        pop_lookup: dict  {uri -> popularity}; URIs absent from the map
                    (never a gold answer in training) get popularity 0.
        cand_ids:   list of lists  candidate URIs per sample.
        memories:   list of tuples  memory vectors per sample.

    Returns:
        memories with one extra element per sample (mutated in place).
    """
    for i in range(len(memories)):
        pop_feat = [float(pop_lookup.get(uri, 0.0)) for uri in cand_ids[i]]
        max_p = max(pop_feat) if pop_feat and max(pop_feat) > 0 else 1.0
        memories[i] = list(memories[i])
        memories[i].append([p / max_p for p in pop_feat])
    return memories


def get_config(config_path="config.yml"):
    with open(config_path, "r") as setting:
        config = yaml.safe_load(setting)
    return config

def print_config(config):
    print("**************** MODEL CONFIGURATION ****************")
    for key in sorted(config.keys()):
        val = config[key]
        keystr = "{}".format(key) + (" " * (24 - len(key)))
        print("{} -->   {}".format(keystr, val))
    print("**************** MODEL CONFIGURATION ****************")

def read_lines(path_to_file):
    data = []
    try:
        with open(path_to_file, 'r') as f:
            for line in f:
                tmp = [float(x) for x in line.strip().split()]
                data.append(tmp)
    except Exception as e:
        raise e

    return data


def dump_ndarray(data, path_to_file):
    try:
        with open(path_to_file, 'wb') as f:
            np.save(f, data)
    except Exception as e:
        raise e

def load_ndarray(path_to_file):
    try:
        with open(path_to_file, 'rb') as f:
            data = np.load(f)
    except Exception as e:
        raise e

    return data

def dump_ndjson(data, file):
    try:
        with open(file, 'w') as f:
            for each in data:
                f.write(json.dumps(each) + '\n')
    except Exception as e:
        raise e

def load_ndjson(file, return_type='array'):
    if return_type == 'array':
        return load_ndjson_to_array(file)
    elif return_type == 'dict':
        return load_ndjson_to_dict(file)
    else:
        raise RuntimeError('Unknown return_type: %s' % return_type)

def load_ndjson_to_array(file):
    data = []
    try:
        with open(file, 'r') as f:
            for line in f:
                data.append(json.loads(line.strip()))
    except Exception as e:
        raise e
    return data

def load_ndjson_to_dict(file):
    data = {}
    try:
        with open(file, 'r') as f:
            for line in f:
                data.update(json.loads(line.strip()))
    except Exception as e:
        raise e
    return data

def dump_json(data, file, indent=None):
    try:
        with open(file, 'w') as f:
            json.dump(data, f, indent=indent)
    except Exception as e:
        raise e

def load_json(file):
    try:
        with open(file, 'r') as f:
            data = json.load(f)
    except Exception as e:
        raise e
    return data

def dump_dict_ndjson(data, file):
    try:
        with open(file, 'w') as f:
            for k, v in data.items():
                line = json.dumps({k: v}) + '\n'
                f.write(line)
    except Exception as e:
        raise e

def load_gzip_json(file):
    try:
        with gzip.open(file, 'r') as f:
            data = json.load(f)
    except Exception as e:
        raise e
    return data

def get_all_files(dir, recursive=False):
    if recursive:
        return [os.path.join(root, file) for root, dirnames, filenames in os.walk(dir) for file in filenames if os.path.isfile(os.path.join(root, file)) and not file.startswith('.')]
    else:
        return [os.path.join(dir, filename) for filename in os.listdir(dir) if os.path.isfile(os.path.join(dir, filename)) and not filename.startswith('.')]

# Print iterations progress
def printProgressBar(iteration, total, prefix = '', suffix = '', decimals = 1, length = 100, fill = '█'):
    """
    Call in a loop to create terminal progress bar
    @params:
        iteration   - Required  : current iteration (Int)
        total       - Required  : total iterations (Int)
        prefix      - Optional  : prefix string (Str)
        suffix      - Optional  : suffix string (Str)
        decimals    - Optional  : positive number of decimals in percent complete (Int)
        length      - Optional  : character length of bar (Int)
        fill        - Optional  : bar fill character (Str)
    """
    percent = ("{0:." + str(decimals) + "f}").format(100 * (iteration / float(total)))
    filledLength = int(length * iteration // total)
    bar = fill * filledLength + '-' * (length - filledLength)
    print('\r%s |%s| %s%% %s' % (prefix, bar, percent, suffix), end = '\r')
