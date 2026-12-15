# Which image embeddings align best with EEG, and do they transfer to a new person?

Course project on THINGS-EEG2. We train an EEG encoder to match frozen image embeddings and test it with
200-way zero-shot image retrieval: given the EEG recorded while a person looked at one of 200 test images,
find that image.

- **H1:** CLIP embeddings (image–text training) align better with EEG than DINOv2 embeddings (images only).
- **H2:** on a person the model has never seen (leave-one-subject-out), accuracy drops for both models
  but stays above chance (0.5% top-1).
- **E1 (exploratory, added later):** does the answer depend on the layer of the image encoder, and what property
  of a layer explains how well it aligns with EEG?

## Results (17 channels, test set, 10 subjects)

Top-1 / top-5 in %, mean ± std over subjects. CNN: 3 seeds (10 seeds for layer targets), models refitted on
train+validation. Chance: 0.5 / 2.5.

| Setting | Model / target | Top-1 | Top-5 |
|---|---|---|---|
| Within subject | CNN, CLIP final | 20.8 ± 2.2 | 50.1 ± 5.0 |
| Within subject | CNN, DINOv2 final | 12.8 ± 3.2 | 36.3 ± 2.9 |
| Within subject | CNN, CLIP layer 5, centered | 37.7 ± 3.9 | 73.5 ± 3.6 |
| Within subject | CNN, DINOv2 layer 4, centered | 37.6 ± 3.3 | 74.8 ± 3.7 |
| Within subject | Ridge, CLIP layer 5, centered | 30.5 ± 4.0 | 62.8 ± 5.6 |
| Within subject | Ridge, DINOv2 layer 4, centered | 27.5 ± 3.3 | 58.7 ± 5.1 |
| Leave-one-subject-out | CNN, CLIP final | 6.8 ± 2.1 | 21.5 ± 5.5 |
| Leave-one-subject-out | CNN, DINOv2 final | 5.7 ± 1.8 | 19.0 ± 3.2 |
| Leave-one-subject-out | CNN, CLIP layer 5, centered | 9.3 ± 3.5 | 30.1 ± 7.5 |
| Leave-one-subject-out | CNN, DINOv2 layer 4, centered | 8.2 ± 3.5 | 27.0 ± 8.1 |

- **H1 (final embeddings):** within subject CLIP beats DINOv2 by 8.0 pp (10 of 10 subjects, Wilcoxon p = 0.002).
  The ranking depends on the layer: CLIP layer 5 and DINOv2 layer 4 are about equally good.
- **H2:** every subject stays far above chance on a new subject.
- **Temperature matters:** raw intermediate layers are nearly collinear and need a very small InfoNCE temperature
  (τ ≈ 0.001–0.003, versus 0.03–0.07 for final embeddings). With τ tuned, centering is not needed for the CNN
  (it is for Ridge).
- Exact numbers, tests and caveats are in the paper: [`paper/EEG_NeuralDec.pdf`](paper/EEG_NeuralDec.pdf).

## Repository layout

| Path | Contents |
|---|---|
| `eeg_data/` | Shared data loaders: `within_subject()`, `loso()`, preprocessing. See [`eeg_data/README.md`](eeg_data/README.md). |
| `preproc_out/` | Fixed split and preprocessing statistics (`split_concepts.json`, `preproc_stats.json`) and the preprocessing analyses. Do not edit by hand. |
| `paper/` | The paper as a PDF (`EEG_NeuralDec.pdf`). |
| `scripts/download_osf.py` | Downloads THINGS-EEG2 from OSF and lays it out as the code expects. |
| `notebooks/` | Colab notebooks, listed below. |

### Notebooks

| Notebook | What it does | Main outputs |
|---|---|---|
| `EDA.ipynb` | Exploratory analysis of all subjects, 17 vs 63 channels | figures, summary numbers |
| `split_and_preprocessing.ipynb` | Fixes the validation concepts, LOSO folds and per-subject normalisation statistics | `preproc_out/*.json` |
| `loader_within_subject.ipynb`, `loader_LOSO.ipynb` | Standalone versions of the shared loaders | — |
| `image_embeddings.ipynb` | Frozen CLIP ViT-B/16 (512-d) and DINOv2 ViT-B/14 (768-d) final embeddings for all images | `embeddings/{clip,dino}_{train,test}.npy` |
| `EEG_Ridge_experiments.ipynb` | Ridge baseline on final embeddings **and on all 12 layers** of both encoders (raw and centered), within subject and LOSO | `ridge_experiments/` (incl. `dino_layers/`, `clip_layers/`) |
| `EEG_CNN_train_full_normalization.ipynb` | **Main experiment (17 channels):** EEGNet-style CNN + InfoNCE, tuning, ablations, layer targets, train+val refit, statistics | `results.csv`, `tuning.csv`, `ablations.csv`, `layer_sweep_cnn.csv` |
| `EEG_CNN_train_full_normalization_all_seeds.ipynb` | The same notebook with all seeds (10 seeds for layer targets) | same files |
| `EEG_CNN_train_63ch.ipynb` | Ablation: the same CNN on the 63-channel data | `ch63/` |
| `Layer_CKA_RSA.ipynb` | CKA between layers of CLIP and DINOv2, RSA against low-level and semantic references, link to decoding accuracy | `cka_rsa/` |

## Setup

The notebooks are written for Google Colab (GPU T4 or better for the CNN and the embeddings; High-RAM for Ridge)
but also run elsewhere. Python packages: [`requirements.txt`](requirements.txt). Code license: [`LICENSE`](LICENSE)
(the data have their own, see below).

Three environment variables, all optional (set them before the first cell):

| Variable | Meaning | Default |
|---|---|---|
| `NEURAL_DECODING_OUT` | the single output folder of all notebooks (embeddings, layer features, results CSVs) | `/content/drive/MyDrive/Neural-Decoding` (Google Drive is mounted only when this is not set) |
| `EEG_LOCAL_ROOT` | folder with the EEG and images made by `scripts/download_osf.py`; used in place and never deleted | not set: download from Hugging Face |
| `EEG_WORK` | scratch folder for downloaded and unpacked files | `/content` |

Each notebook resumes from what is already in the output folder, so after a disconnect run all cells again.

### Getting the data

There are two ways. The notebooks accept both.

**A. From OSF (anyone).** The data are the official THINGS-EEG2 files (Gifford et al., 2022, CC-BY 4.0,
https://osf.io/3jk45/). Download and arrange them with:

```bash
python scripts/download_osf.py --root /data/things_eeg2                  # 17 channels + images (~12 GB)
python scripts/download_osf.py --root /data/things_eeg2 --channels both  # also the 63-channel version (~42 GB more)
```

Then point the code at that folder:

```python
import os; os.environ['EEG_LOCAL_ROOT'] = '/data/things_eeg2'     # CNN notebooks
import eeg_data
eeg_data.configure(local_root='/data/things_eeg2', config_dir='preproc_out')   # shared loaders
```

**B. From the team's Hugging Face copy** (private; needs a Colab Secret `HF_TOKEN`): the notebooks read
`things-eeg2/things-eeg2-preprocessed` by default.

### Using the loaders

```python
!git clone https://github.com/AnnaAkhlamova/Neural_decoding_eeg_image.git /content/Neural_decoding_eeg_image
import sys; sys.path.insert(0, '/content/Neural_decoding_eeg_image')
from eeg_data.common import configure, info
from eeg_data.within_subject import within_subject
from eeg_data.loso import loso

configure(repo_id='things-eeg2/things-eeg2-preprocessed',
          config_dir='/content/Neural_decoding_eeg_image/preproc_out')   # optional: preproc_out/ of the repository is the default
print(info())      # config_id must be 03e3ad5453bd for everyone

d = within_subject('sub-01')             # X_train (14890, 17, 60), X_val (1650, 17, 60)
L = loso('sub-01')                       # 7 training subjects, 2 validation subjects
```

### Order to reproduce the results

1. `image_embeddings.ipynb` — final embeddings (the images come from OSF or Hugging Face).
2. `EEG_Ridge_experiments.ipynb` — Ridge baseline and the per-layer features (`ridge_experiments/*_layers/`);
   the CNN layer targets read these files.
3. `EEG_CNN_train_full_normalization.ipynb` (or the `_all_seeds` version) — the main CNN experiments.
   If `split_concepts.json` and `preproc_stats.json` are missing in the Drive folder, they are fetched from
   `preproc_out/` of this repository.
4. `Layer_CKA_RSA.ipynb` — layer analysis (reads `layer_sweep_cnn.csv` from step 3 if present).
5. Optional: `EEG_CNN_train_63ch.ipynb` (63 channels); it also accepts `EEG_LOCAL_ROOT` (data from `scripts/download_osf.py --channels 63`).

## Data and protocol

- THINGS-EEG2 (Gifford et al., 2022): 10 subjects, 16,540 training images (1,654 concepts), 200 test images
  from 200 other concepts.
- Input: 17 posterior/occipital channels, 0–590 ms after stimulus onset (60 time points). Robust per-channel
  normalisation fitted on training concepts only, clipped at ±6. Repetitions are averaged (4 for training
  images, 80 for test images).
- Validation: 165 of the training concepts are held out for model selection.
- Leave-one-subject-out: 7 training subjects and 2 validation subjects per fold during model selection.
  The new subject is normalised with statistics pooled over the training subjects (7 during selection, the 9
  other subjects in the final train+validation refit).
- The 200 test images are used only once, for the final evaluation.

## Team

| Member | Responsibility |
|---|---|
| Anna | EEG preprocessing, splits, EDA, repository structure |
| Daryna | CLIP and DINOv2 embeddings, Ridge baseline and experiments |
| Liliia | EEG encoder and InfoNCE loss |
| Mariana | Evaluation, run script, results tables |
| Oksana | Training loop, shared configuration, tuning |
