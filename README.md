<div align="center">
<h1>EEG-EditBench</h1>

**Probing Visual Information in EEG–Image Retrieval Models with Controlled Image Edits**

<a href="https://arxiv.org/abs/2607.27857"><img src="https://img.shields.io/badge/arXiv-2607.27857-b31b1b.svg" alt="arXiv"></a>
<a href="https://xiaozhangyes.github.io/EEG-EditBench/"><img src="https://img.shields.io/badge/Project-Page-blue" alt="Project Page"></a>
<a href="https://huggingface.co/datasets/xiaozgg/EEG-EditBench"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-yellow" alt="Hugging Face Dataset"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue" alt="MIT License"></a>
</div>

This work presents EEG-EditBench. Beyond 200-way retrieval, it asks a more direct question: can EEG-to-image models distinguish the viewed image from an edited version in which only one visual element has been changed?

![EEG-EditBench overview](docs/static/images/teaser.png)

## Dataset

EEG-EditBench is built from the 200 THINGS-EEG2 test images. It contains 2,137 quality-controlled edits covering object identity, attributes, background, and object presence.

![Controlled edit types](docs/static/images/edit_taxonomy.png)

The complete dataset, including the 200 source images, edited images, and metadata, is available on [Hugging Face](https://huggingface.co/datasets/xiaozgg/EEG-EditBench). After downloading it, place the images under `data/images/`:

```text
data/images/
└── 00001_aircraft_carrier/
    ├── aircraft_carrier_06s.jpg
    ├── attribute/
    ├── background/
    ├── replacement/
    └── removal/
```

### THINGS-EEG2

Download the original and preprocessed EEG recordings and stimulus images from the official resources:

- [THINGS-EEG2 data release (OSF)](https://osf.io/3jk45/)
- [Dataset project page](https://www.alegifford.com/projects/eeg_dataset/)
- [Official preprocessing code](https://github.com/gifale95/eeg_encoding)

When evaluating a model directly, preprocess the EEG data according to that model's requirements and pass its location through `--eeg-data`.

## Usage

### Preparation

```bash
git clone https://github.com/XiaoZhangYES/EEG-EditBench.git
cd EEG-EditBench
python -m pip install -e .
```

### Evaluate with embeddings

Prepare an `embeddings.npz` file containing:

- `query_ids` and `query_embeddings` for EEG queries;
- `image_ids` and `image_embeddings` for the source and edited images.

Then run:

```bash
python scripts/evaluate.py embeddings \
  --manifest manifests/eeg_editbench.jsonl \
  --input embeddings.npz \
  --metric cosine \
  --output results.json
```

The similarity metric can be `cosine` or `dot`.

### Evaluate with a model

Copy [`examples/model_adapter_template.py`](examples/model_adapter_template.py) and connect its three methods to your model. The adapter loads the checkpoint and produces EEG-to-image scores; the benchmark handles image paths and metric computation.

```bash
python scripts/evaluate.py model \
  --manifest manifests/eeg_editbench.jsonl \
  --adapter path/to/my_adapter.py \
  --adapter-config path/to/model_config.json \
  --eeg-data path/to/things_eeg2_test_data \
  --output results.json
```

Prepared score matrices are also supported. See [`docs/evaluation.md`](docs/evaluation.md) for the input format and command.

### Evaluation outputs

Each run writes one `results.json` containing:

- 200-way Original accuracy;
- EP-Top1 accuracy;
- Identity, Attribute, Background, Removal, and Overall 2AFC accuracy.

Ties are counted as incorrect.

## Dataset Construction

![EEG-EditBench construction pipeline](docs/static/images/pipeline.png)

Install the optional construction dependencies:

```bash
python -m pip install -e '.[construction]'
```

The construction pipeline is organized as explicit stages for source understanding, edit-target generation, edit-prompt generation, image editing, quality control, and final filtering:

```text
source-manifest -> source-understanding -> *-targets -> *-prompts
                -> images -> result-manifest -> quality-control -> filter
```

List all stages or inspect the options for one stage with:

```bash
eeg-editbench-build --help
eeg-editbench-build source-understanding --help
```

All prompts are stored as editable Markdown files under [`prompts/`](prompts/), so users can inspect or replace them without changing the Python code.

## Acknowledgement

EEG-EditBench is built on the THINGS-EEG2 test set. We thank the dataset authors for making the EEG recordings, stimulus images, and preprocessing resources publicly available.

We also thank the authors of the following models for releasing the implementations used in our evaluation:

- [NICE](https://github.com/eeyhsong/NICE-EEG)
- [MB2C](https://github.com/leeh2213/MB2C)
- [ATM](https://github.com/dongyangli-del/EEG_Image_decode)
- [UBP](https://github.com/HaitaoWuTJU/Uncertainty-aware-Blur-Prior)
- [ATS](https://github.com/LukunWuXDU/ATS)
- [Brain-HIVE](https://github.com/ssshamiii/Brain-HIVE)
- [HyFI](https://github.com/SangMin316/HyFI)
- [NeuroBridge](https://github.com/feroooooo/NeuroBridge)

## License

The code in this repository is released under the [MIT License](LICENSE). Please refer to the [Hugging Face dataset page](https://huggingface.co/datasets/xiaozgg/EEG-EditBench) for the dataset release information.

## Citation

```bibtex
@misc{zhang2026eegeditbench,
  title         = {EEG-EditBench: Probing Visual Information in EEG--Image Retrieval Models with Controlled Image Edits},
  author        = {Kaifan Zhang and Lihuo He and Yuqi Ji and Junjie Ke and Lukun Wu and Tianhao You and Xinbo Gao},
  year          = {2026},
  eprint        = {2607.27857},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2607.27857}
}
```
