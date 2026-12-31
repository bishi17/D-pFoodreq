def mean_gold_popularity(memories, gold_answer_indices, popularity_index):
    """Return each question's mean normalized frequency over all gold answers."""
    if len(memories) != len(gold_answer_indices):
        raise ValueError('Memory and gold-answer batch sizes do not match.')

    means = []
    for sample_id, (memory, gold_indices) in enumerate(zip(memories, gold_answer_indices)):
        gold_indices = [int(index) for index in gold_indices]
        if not gold_indices:
            raise ValueError('Training sample {} has no gold answer.'.format(sample_id))

        # The popularity feature is appended by compute_popularity_features as the
        # LAST column of each pre-sampling memory (index len(memory)-1), NOT at
        # POP_FEATURE_INDEX (which is the index in the post-sampling selected_memories).
        popularity = memory[-1]
        gold_values = [float(popularity[index]) for index in gold_indices]
        means.append(sum(gold_values) / float(len(gold_values)))

    return means
