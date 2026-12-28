# KMNetV2-FSL: federated histopathology classification, one script

`kmnetv2_fsl.py` runs one dataset from start to finish: division of the training images among the clients, start from
ImageNet weights or from the model of another dataset (shared learning), federated training of KMNetV2 (MobileNetV2 and
a B-spline KAN head) over several seeds, statistics, and a weight file that can start the next dataset.

It belongs to the paper *KMNetV2-FSL: An Efficient Federated Learning Framework with Cross-Dataset Shared Learning for
Histopathological Image Classification*. The same script trains the other configurations of the paper: the centralised
baseline, federated training with the dense head, with and without shared learning, and the backbones DenseNet121 and VGG19.

Besides the script:

* `KMNetV2-FSL_supplementary_material.pdf`: the supplementary document of the article (Sections S-I to S-IV, Algorithm S1,
  Figs. S1 and S2, Tables S1 to S6).
* `paper_tables/`: from the results of every seed to Tables VI, VIII, and IX, Supplementary Tables S2 and S4, and the derived
  numbers of Sections III-A, IV-B, IV-C, and S-III (`python tables_from_results.py`, no images needed).
* `small_scale_controls/`: code and results of the matched controls at small scale (Section IV-E and Supplementary Section S-IV).
  They run on a computer without a GPU.

## Install

```bash
pip install -r requirements.txt        # Python 3.9 to 3.11
```

`requirements_tested.txt` lists the exact versions with which the script and the controls were tested. Every run writes its own
versions to `run_settings.json`.

## Run

```bash
# 1. PH-Neg from ImageNet weights: a source model that has seen no other dataset
python kmnetv2_fsl.py --dataset PH-Neg --train-dir /data/phneg/train --test-dir /data/phneg/test \
    --num-clients 3 --seeds 0 1 2 3 4 --no-sl \
    --output-weights phneg_from_imagenet.pkl --output-dir out_phneg_from_imagenet

# 2. Chaoyang with shared learning from that model: KMNetV2-FSL
python kmnetv2_fsl.py --dataset Chaoyang --train-dir /data/chaoyang/train --test-dir /data/chaoyang/test \
    --classes N SL AC AD --num-clients 4 --seeds 0 1 2 --init-weights phneg_from_imagenet.pkl \
    --output-weights chaoyang_from_phneg.pkl --output-dir out_chaoyang_from_phneg
```

**Which options give which row of the paper.** The data options stay the same; use another `--output-dir` for every row.

| Row | Options |
|---|---|
| Source models S1 (Chaoyang) and S2 (PH-Neg), Table III | `--no-sl` |
| KMNetV2-FSL (FL + SL + KAN), Tables VI to X | `--init-weights` with the weights of S2; for PH-Neg with those of S1 |
| Centralised baseline, Tables VI to X | `--centralised --head dense --no-sl` |
| FL, Tables V, VIII, and X | `--head dense --no-sl` |
| FL + SL, Table X | `--head dense --init-weights`, with a source that was trained with `--head dense` as well |
| DenseNet121 and VGG19, Table V | `--backbone DenseNet121` (or `VGG19`) `--head dense --no-sl` |

At the start of every seed the script prints what the model was started from and what its source had been trained on, for
example `The source was trained on: ImageNet -> PH-Neg`. If the source has already seen the target dataset, it says so.
Keep the printed output: add `2>&1 | tee NAME.log` to the command.

| Dataset | `--classes` | `--num-clients` | Seeds in the paper |
|---|---|---|---|
| PCamV1 | `NM PM` | 10 | 0 1 2 |
| IDC | `Non-IDC IDC` | 5 | 0 1 2 |
| Chaoyang | `N SL AC AD` | 4 | 0 1 2 |
| PH-Neg | `ET MF PV` | 3 | 0 1 2 3 4 |

**The order of the classes matters.** The class map of the transfer and the division among the clients follow it. The paper uses
the order of Table II, given above; `--classes` takes the names of the class folders in this order. Without the option the
folders are read alphabetically, which is another order for IDC and Chaoyang.

**Lists of the split and the clients without training.** Add `--clients-only` to a command. In less than a minute, and without
TensorFlow, the script writes the images of every client and of the test set to `--output-dir` and stops. With the four datasets
as split in the paper the table of the clients is Supplementary Table S3.

```bash
python kmnetv2_fsl.py --dataset Chaoyang --train-dir /data/chaoyang/train --test-dir /data/chaoyang/test \
    --classes N SL AC AD --num-clients 4 --clients-only --output-dir lists_chaoyang
```

## Results on disk

| File | Content |
|---|---|
| `results_summary.json` | per seed: test accuracy, Macro-AUC, rounds executed, round kept, best validation accuracy, start of the model, confusion matrix; means and standard deviations |
| `seed_N/test_predictions.npz` | predicted probabilities, true labels and file names of the test images |
| `seed_N/confusion_matrix.csv`, `seed_N/curves.csv` | confusion matrix; accuracy and loss after every round |
| `client_table.csv`, `client_files.csv` | images per client and class; client and use (training, validation) of every image |
| `test_files.csv` | every image of the test set |
| `run_settings.json` | command, all settings, package versions |
| report and three figures | the seed with the median test accuracy |

## Settings

The defaults are those of Table IV of the paper. The most important switches:

| Option | Meaning |
|---|---|
| `--no-sl` | start from ImageNet weights, on purpose |
| `--classes` | order of the class folders (see above) |
| `--clients-only` | write the lists of the clients and of the test set, then stop |
| `--init-weights FILE` | start from the model in FILE. A missing or unsuitable file stops the run |
| `--freeze-backbone` / `--train-backbone` | train the head only (0.24 M parameters) / the whole network (2.46 M parameters, default) |
| `--bn-momentum M` | momentum of the batch-normalisation averages while the backbone is trained. Without the option, it is the one that the backbone has in Keras: 0.999 for MobileNetV2, 0.99 for DenseNet121 (VGG19 has no such layers). On small datasets a client makes few steps per round, and the averages, which are used for validation and testing, then follow the data slowly; the script prints by how much. 0.9 avoids this |
| `--head kan` / `dense` | the B-spline KAN head (default) / the classifier of the baselines: 1,024 ReLU units and a softmax layer |
| `--backbone NAME` | `MobileNetV2` (default), `DenseNet121` or `VGG19` |
| `--centralised` | one model on the pooled training images of all clients, evaluated after every three epochs and stopped by the same rule. The three centralised runs on Chaoyang in the paper were evaluated after every epoch, with a patience of eight epochs; their epoch was chosen by validation accuracy (Supplementary Section S-III) |
| `--handoff val` / `test` | which seed's weights are saved: median best validation accuracy (paper, default) or median test accuracy |
| `--shared-optimizer` | one Adam state for all clients instead of a new one for every client and round |

Licence: MIT (`LICENSE`); the datasets have their own licences.
