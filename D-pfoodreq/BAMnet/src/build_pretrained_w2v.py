import argparse
import os

from core.utils.utils import load_json
from core.utils.generic_utils import load_embeddings


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-emb', '--embed_path', required=True, type=str, help='path to the pretrained word embeddings')
    parser.add_argument('-data_dir', '--data_dir', required=True, type=str, help='path to the data dir')
    parser.add_argument('-out', '--out_path', required=True, type=str, help='path to the output path')
    args = parser.parse_args()

    vocab_dict = load_json(os.path.join(args.data_dir, 'vocab2id.json'))
    load_embeddings(vocab_dict, args.embed_path, args.out_path)
