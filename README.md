# Setup

Create venv:

```bash
uv venv
```

Activate venv:

```bash
source .venv/bin/activate
```

Sync packages:

```bash
uv sync
```

# Multiple views on a dataset

In this project we explore multiple different views on the SemEval dataset, to explore the effect of different preprocessing and task defintions on the performance of a model.

## Multitask vs Single task

Train on a combination of all four tracks, treating each track as a separate task (multitask) or combining all tracks into a single task (single task):

```bash
uv run machamp-nlp/train.py --dataset_configs configs/sem-eval-all-langs-multitask.json  --parameters_config params.json
```

```bash
uv run machamp-nlp/train.py --dataset_configs configs/sem-eval-all-langs.json  --parameters_config params.json
```

## Collapsed vs Non-collapsed

Compare the performance of a model trained on the original daatset vs one trained on a multitask version which contains both the original dataset and a version of the dataset where the labels have been collapsed into a binary set of ENTAILMENT vs NON-ENTAILMENT. Replace {track} with one of the four tracks (english, spanish, basque, multi):

NOTE: These versions uses macro-F1 as the main metric, rather than hard-consistency. This is because the collapsed labels are binary, and hard-consistency is not a meaningful metric for binary classification.

```bash
uv run machamp-nlp/train.py --dataset_configs configs/sem-eval-{track}-collapsed.json  --parameters_config params.json
```

```bash
uv run machamp-nlp/train.py --dataset_configs configs/sem-eval-{track}.json  --parameters_config params.json
```

## Single language vs Multilingual

Train on a single language, or train first on a single language and then finetune on a multilingual dataset:

```bash
uv run machamp-nlp/train.py --dataset_configs configs/sem-eval-english-two-stage-stage-one.json --parameters_config params.json
```

```bash
uv run machamp-nlp/train.py --dataset_configs configs/sem-eval-english-two-stage-stage-one.json configs/sem-eval-english-two-stage-stage-two.json  --parameters_config params.json --sequential
```


## Different loss function

TODO: Add description of different loss functions and how to run them.
