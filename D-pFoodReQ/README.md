# D-pFoodReQ · 基于答案频次感知的受约束食物推荐

给定食材偏好、禁用食材和营养要求，模型从 FoodKG 获取候选菜谱，按候选与问题的匹配程度排序。D-pFoodReQ 在训练时使用候选集内的相对答案频次、频次评分分支和问题损失重加权，在推理时将频次分支的输入置零。答案频次指一道菜谱在整个训练集中作为正确答案出现的次数。

[研究论文](https://doi.org/10.3390/foods15193418) · [pFoodReQ 上游项目](https://github.com/hugochan/PFoodReq)

## 目录与入口

| 路径 | 用途 |
| --- | --- |
| [data_builder/src/](data_builder/src/) | pFoodReQ 问题生成与划分脚本、问答模板和数据读写工具 |
| [BAMnet/D-Poodreq/src/](BAMnet/D-Poodreq/src/) | D-pFoodReQ 和五种变体，含频次建模、训练损失、推理与评估代码 |
| [BAMnet/pfoodreq/src/](BAMnet/pfoodreq/src/) | pFoodReQ、GoldPop、P-BOW 和 P-MatchNN |
| 各分支的 `src/config/` | 每种方法各有三份 YAML 实验配置 |
| 各分支的 `src/core/` | 数据处理、模型、问答接口和指标函数 |

`D-Poodreq` 是工程内的方法目录名。两个分支各有独立的 `core` 包。训练和推理时请进入对应分支的 `src` 目录，确保 YAML 中的相对路径有效。

## 数据来源与划分

实验采用 [pFoodReQ 提供的 FoodKG 子图及问答生成方法](https://github.com/hugochan/PFoodReq#create-a-kbqa-dataset)。[generate_all_qa.py](data_builder/src/generate_all_qa.py) 读取菜谱知识图谱，结合[问题模板](data_builder/src/config/data_config.py)生成单标签及多标签约束问题。[上游脚本来源](https://github.com/hugochan/PFoodReq/blob/master/data_builder/src/generate_all_qa.py)。

生成脚本初始化 NumPy 随机种子为 1234，预留约 10% 的食物标签作为域外标签。域内问题打乱后，前 60% 用于训练，随后 20% 用于验证，其余域内问题与全部域外问题合并为测试集。输入图谱版本、集合遍历顺序和运行环境均可能影响重新生成的问题。比较不同方法时，请固定并共用同一批生成文件、词表和向量。

源码包不含数据集、知识图谱、词向量、训练权重或预测结果。运行时请在本地准备以下资源，路径相对于项目根目录。

| 资源 | 放置路径 |
| --- | --- |
| pFoodReQ 提供的菜谱子图，逐行 JSON 格式 | `BAMnet/data/recipe_kg/recipe_kg.json` |
| [GloVe 840B 300 维词向量](https://nlp.stanford.edu/projects/glove/)文本文件 | `BAMnet/data/glove.840B.300d.txt` |

## 运行环境

[requirements.txt](requirements.txt) 列出工程环境中的主要依赖版本。建议使用独立的 Linux x86_64 环境，参考 Python 3.6.9、PyTorch 0.4.1、RapidFuzz 0.3.0 和 PyYAML 5.1 准备兼容的安装包，并安装 NLTK 英文分词资源 `punkt`。不同平台对旧版 PyTorch 的支持情况不同。

## 生成问答与预处理

从项目根目录运行以下命令。生成脚本写出 `train_qas.json`、`valid_qas.json` 和 `test_qas.json`，每行一道问题。预处理脚本构建训练和验证向量，并保留原始测试问题供在线推理使用。

```bash
mkdir -p BAMnet/data/kbqa_raw BAMnet/D-Poodreq/data/kbqa
python data_builder/src/generate_all_qa.py \
  -recipe BAMnet/data/recipe_kg/recipe_kg.json \
  -o BAMnet/data/kbqa_raw -out_of_domain_ratio 0.1 -split_ratio 0.6 0.2

python BAMnet/D-Poodreq/src/build_all_data.py \
  -data_dir BAMnet/data/kbqa_raw \
  -kb_path BAMnet/data/recipe_kg/recipe_kg.json \
  -out_dir BAMnet/D-Poodreq/data/kbqa
cp BAMnet/data/kbqa_raw/test_qas.json BAMnet/D-Poodreq/data/kbqa/

python BAMnet/D-Poodreq/src/build_pretrained_w2v.py \
  -emb BAMnet/data/glove.840B.300d.txt \
  -data_dir BAMnet/D-Poodreq/data/kbqa \
  -out BAMnet/D-Poodreq/data/kbqa/glove_pretrained_300d_w2v.npy
```

在首次准备基线目录时可创建相对软链接，供两个分支共享预处理数据。若系统不支持软链接，可将同一份 `kbqa` 目录复制到 `BAMnet/pfoodreq/data/`。

```bash
mkdir -p BAMnet/pfoodreq/data
ln -s ../../D-Poodreq/data/kbqa BAMnet/pfoodreq/data/kbqa
```

## 训练、推理与评估

以下示例运行 D-pFoodReQ，训练样本打乱种子为 1234。预处理会输出词表、实体类型和关系数量。配置中的 `vocab_size`、`num_ent_types`、`num_relations` 需要与本次生成的映射表大小一致。以下命令将这三个值写入本地运行配置，保留实验配置文件原样。

```bash
cd BAMnet/D-Poodreq/src
mkdir -p ../runs/kbqa ../logs
python - <<'PY'
import json
from pathlib import Path
import yaml

cfg = yaml.safe_load(Path('config/pfoodreq_seed1234.yml').read_text())
data = Path(cfg['data_dir'])
for key, filename in [('vocab_size', 'vocab2id.json'),
                      ('num_ent_types', 'entityType2id.json'),
                      ('num_relations', 'relation2id.json')]:
    cfg[key] = len(json.loads((data / filename).read_text()))
Path('../runs/local.yml').write_text(yaml.safe_dump(cfg))
PY
python train.py --config ../runs/local.yml
python run_online.py --config ../runs/local.yml
python eval.py -i ../runs/kbqa/pfoodreq_full_test_margin_0.9_*_output.json --data_dir ../data/kbqa
```

- `train.py` 根据训练问题中的正确候选 URI 构建 `../data/kbqa/recipe_popularity.json`，再进行训练与验证。该文件仅统计训练正例，同一划分下各方法共用。
- `run_online.py` 读取训练权重和原始测试问题，在 `../runs/kbqa/` 输出含正确答案、推荐结果、推荐实体 URI 和完整候选集的预测文件。
- `eval.py` 读取单份预测文件并计算评估指标。若目录中有多个匹配文件，请将 `-i` 后的通配符换成目标文件的完整路径。Coverage@10 为所有问题前十位推荐实体的并集大小除以测试问题完整候选实体的并集大小。

## 实验配置索引

以下名称均相对于对应分支的 `src/config/`。种子 1234 和 2345 对应“文件名前缀”加 `_seed1234.yml` 或 `_seed2345.yml`。第三份配置的文件名见最后一列。

| 分支 | 方法 | 文件名前缀 | 种子 3456 的文件 |
| --- | --- | --- | --- |
| D-Poodreq | D-pFoodReQ | `pfoodreq` | `pfoodreq.yml` |
| D-Poodreq | w/o Intervention | `pfoodreq_no_dop` | `pfoodreq_no_dop.yml` |
| D-Poodreq | w/o Reweighting | `pfoodreq_no_ips` | `pfoodreq_no_ips.yml` |
| D-Poodreq | w/ Original Loss | `pfoodreq_original_loss` | `pfoodreq_original_loss.yml` |
| D-Poodreq | Reweighting-only | `pfoodreq_reweighting_only` | `pfoodreq_reweighting_only_seed3456.yml` |
| D-Poodreq | Mean-gold | `pfoodreq_mean_gold` | `pfoodreq_mean_gold_seed3456.yml` |
| pfoodreq | pFoodReQ | `pfoodreq` | `pfoodreq.yml` |
| pfoodreq | GoldPop | `pfoodreq_goldpop` | `pfoodreq_goldpop.yml` |
| pfoodreq | P-BOW | `pbow` | `pbow.yml` |
| pfoodreq | P-MatchNN | `pmatchnn` | `pmatchnn.yml` |

切换方法时，在对应分支下选取配置，训练和推理使用同一份运行配置。预测文件名随 `model_file` 变化，请以推理结束时打印的路径为准。各配置的 `seed` 用于初始化打乱训练样本顺序的 NumPy 随机状态。三次运行共享同一数据划分，分别计算指标后报告均值与样本标准差。
