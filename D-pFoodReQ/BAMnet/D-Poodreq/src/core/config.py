import string

STOPWORDS = {'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", "you've", "you'll", "you'd", 'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', "she's", 'her', 'hers', 'herself', 'it', "it's", 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between', 'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don', "don't", 'should', "should've", 'now', 'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn', "couldn't", 'didn', "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't", 'isn', "isn't", 'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn', "needn't", 'shan', "shan't", 'shouldn', "shouldn't", 'wasn', "wasn't", 'weren', "weren't", 'won', "won't", 'wouldn', "wouldn't"}
STOPWORDS.update(string.punctuation)

# Vocabulary
RESERVED_TOKENS = {'PAD': 0, 'UNK': 1}
RESERVED_ENTS = {'PAD': 0, 'UNK': 1}
RESERVED_ENT_TYPES = {'PAD': 0, 'UNK': 1}
RESERVED_RELS = {'PAD': 0, 'UNK': 1}

extra_vocab_tokens = ['alias', 'true', 'false', 'num', 'bool'] + \
    ['tag', 'ingredient', 'dish', 'recipe'] + \
    ['np', 'organization', 'date', 'number', 'misc', 'ordinal', 'duration', 'person', 'time', 'location'] + \
    ['__np__', '__organization__', '__date__', '__number__', '__misc__', '__ordinal__', '__duration__', '__person__', '__time__', '__location__']

extra_rels = ['alias']
extra_ent_types = ['num', 'bool']


# BAMnet entity mention types
topic_mention_types = {'tag', 'ingredient', 'dish_recipe'}
# delex_mention_types = {'date', 'time', 'ordinal', 'number'}
delex_mention_types = {'date', 'ordinal', 'number'}
constraint_mention_types = delex_mention_types

CONSTRAINT_TYPES = {'pad': 0, 'positive': 1, 'negative': 2, 'optional': 3}

# === Memory layout indices after dynamic_ctx_negative_sampling / pad_ctx_memory ===
# selected_memories layout:  [0] mem_size,
#   [1] cand_ans_bows,        [2] cand_ans_bows_len,
#   [3] cand_ans_entities,    [4] cand_ans_type_bows,
#   [5] cand_ans_types,       [6] cand_ans_type_bows_len,
#   [7] cand_ans_path_bows,   [8] cand_ans_paths,
#   [9] cand_ans_path_bows_len,
#   [10] ctx_bow,             [11] ctx_marks,
#   [12] ctx_bow_len,         [13] ctx_num,
#   [14] cand_ans_ctx_relation_bows, [15] topic_key_ent_type_bows,
#   [16] topic_key_ent_type,  [17] topic_key_ent_type_bows_len,
#   [18] POP_FEATURE_INDEX — popularity propensity feature (optional, appended after preproc)
POP_FEATURE_INDEX = 18
NUM_BASE_FEATURES = 18
