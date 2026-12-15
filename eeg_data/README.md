# eeg_data: shared THINGS-EEG2 loaders

One implementation of the split and the preprocessing for the whole team.

| File | What it contains |
|---|---|
| `common.py` | data access (Hugging Face or a local copy), config files, `preprocess` (shared by both splits) |
| `within_subject.py` | `within_subject(s)`: train, validation and test on the same person |
| `loso.py` | `loso(s)`: leave-one-subject-out (7 training, 2 validation, 1 test person) |

The numbers (165 validation concepts, LOSO folds, per-subject statistics, clip K, window) are read from `split_concepts.json` and `preproc_stats.json` in `preproc_out/` of this repository (the default; set another folder with `eeg_data.configure(config_dir=...)` or the environment variable `EEG_CONFIG_DIR`). They come from `notebooks/split_and_preprocessing.ipynb`. Do not edit them by hand.
`eeg_data.info()['config_id']` must be the same for everybody (currently `03e3ad5453bd`).

## Where the data come from
Either a local copy or the Hugging Face dataset (the team's private copy; needs a token).

**Local copy (anyone).** Make it with `python scripts/download_osf.py --root /data/things_eeg2` (official OSF files), then
```python
import eeg_data
eeg_data.configure(local_root='/data/things_eeg2')      # or: export EEG_LOCAL_ROOT=/data/things_eeg2
```
The folder must contain `eeg/17ch/sub-XX/preprocessed_eeg_{training,test}.npy` and `images/...`.

**Hugging Face.** `eeg_data.configure(repo_id='things-eeg2/things-eeg2-preprocessed')`; the token is taken from the Colab Secret `HF_TOKEN` or the environment variable `HF_TOKEN`.

## Use in Colab
```python
!git clone https://github.com/AnnaAkhlamova/Neural_decoding_eeg_image.git /content/Neural_decoding_eeg_image
!pip install -q huggingface_hub
import sys; sys.path.append('/content/Neural_decoding_eeg_image')
import eeg_data
eeg_data.configure(repo_id='things-eeg2/things-eeg2-preprocessed')
print(eeg_data.info())

from eeg_data.within_subject import within_subject
d = within_subject('sub-03')       # X_train (14890, 17, 60), X_val (1650, 17, 60), idx_train, idx_val

from eeg_data.loso import loso
L = loso('sub-03')                 # 7 training subjects, 2 validation subjects (new-subject normalisation 'B')
L = loso('sub-03', new_subject_norm='A')     # ablation
d = within_subject('sub-03', include_test=True)   # final evaluation only
```
`idx_train` / `idx_val` are row numbers of the 16,540 training images in the order of `eeg_data.train_files()`; test rows follow `eeg_data.test_files()`. Use these orders for the image embeddings.

## Notes
- Repetitions are averaged after clipping (`avg_reps=False` keeps them). Test images are averaged over 80 repetitions, training images over 4.
- Test data are returned only with `include_test=True`.
- `loso()` normalises the new subject with statistics pooled over the 7 training subjects ('B', the setting used during model selection). In the final train+validation refit of the CNN notebooks the statistics are pooled over the 9 non-test subjects instead (`pool9` in `EEG_CNN_train_full_normalization.ipynb`); this is not a `loso()` option.
- The statistics were fitted on the 17-channel files; for another channel set run the preprocessing notebook again and use the new files as `config_dir`.
