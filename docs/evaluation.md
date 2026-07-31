# Running one evaluation

One command evaluates one model run. The output is a single `results.json`
containing:

- 200-way Original accuracy;
- EP-Top1 accuracy;
- Identity, Attribute, Background, Removal, and Overall 2AFC accuracy.

Ties are counted as incorrect.

## Option 1: prepared scores

Create `scores.npz` with three arrays:

| Array | Meaning |
|---|---|
| `query_ids` | EEG concept IDs, such as `00001` |
| `image_ids` | Image paths exactly as written in the manifest |
| `scores` | One row per EEG query and one column per image |

Higher scores must mean a better EEG--image match.

```bash
python scripts/evaluate.py scores \
  --manifest manifests/eeg_editbench.jsonl \
  --input scores.npz \
  --output results.json
```

## Option 2: prepared embeddings

Create `embeddings.npz` with:

- `query_ids` and `query_embeddings`;
- `image_ids` and `image_embeddings`.

The two embedding matrices must have the same feature dimension.

```bash
python scripts/evaluate.py embeddings \
  --manifest manifests/eeg_editbench.jsonl \
  --input embeddings.npz \
  --metric cosine \
  --output results.json
```

`--metric` can be `cosine` or `dot`. Models using another scoring rule should
use the prepared-scores option or the model adapter.

## Option 3: user model

Copy `examples/model_adapter_template.py` and implement three methods:

- `encode_eeg`: produce EEG embeddings in the requested concept order;
- `encode_images`: produce image embeddings in the requested file order;
- `score_matrix`: apply the model's own scoring rule.

Then run:

```bash
python scripts/evaluate.py model \
  --manifest manifests/eeg_editbench.jsonl \
  --adapter path/to/my_adapter.py \
  --adapter-config path/to/model_config.json \
  --eeg-data path/to/things_eeg2_test_data \
  --output results.json
```

The repository resolves image paths automatically from the public manifest.
The adapter is responsible only for loading the user's model and EEG data.
