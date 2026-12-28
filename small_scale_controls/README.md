# Matched controls at small scale

Code, analysis plan, clients and the results of every run behind Section IV-E and Fig. 4 of the paper, Supplementary Section S-IV,
Supplementary Tables S5 and S6, Supplementary Figs. S1(b), S1(c), and S2, and the membership-inference attack in Section III-C.1.

The runs repeat the ablation of the paper and take the method apart on small samples of public datasets: 1,000 training patches of
96 x 96 pixels, four clients, three to ten seeds per arm, 339 runs in all. They show which part does what and how much it
varies, not how large an effect is on the four benchmarks of the paper.

## Files

| File | Content |
|---|---|
| `3_small_study.py` | the study: data, list of all runs, training, test curves |
| `2_run_controls.py` | network (MobileNetV2, projection, layer normalisation, KAN layers), transfer rule, client allocation, FedAvg, FedProx, SCAFFOLD, augmentation, stopping rule. Used by the script above; it can also run the same controls at full size |
| `4_membership.py` | membership-inference attack on the finished models |
| `5_analyse.py` | every number that the paper gives for these runs; writes `analysis/stats6.json` |
| `6_tables.py` | Supplementary Tables S5 and S6, from the results |
| `7_figures.py` | Fig. 4 and Supplementary Figs. S1 and S2, from the results |
| `analysis_plan.txt` | outcomes, comparisons and intervals, written before the compared runs, with dated changes |
| `images.csv` | which images were used: dataset, part, file or position in the archive, slide, label |
| `downloads.txt`, `start.sh` | from the public downloads to the trained models |
| `finish.sh` | from the trained models to the tables and figures; it needs the weights, so after a complete repetition put `repeat/` in the place of `out/` first |
| `out/runs/<name>/run.json` | settings, clients (images per class), accuracy after every round, confusion matrix, versions |
| `out/runs/<name>/test_probs.npz` | predicted probabilities for every test image, in the order of `images.csv` |
| `out/extras/` | further patches of the training slides, inputs and functions of the KAN layers, results of the attack |
| `out/summary.txt`, `analysis/` | results of the analysis, readable and as files |

The images and the trained weights (10 MB per run) are not included.

## Names of the runs

`target__head__sl-start__optimiser__clients__seed`, for example `pcam__kan0__sl-positional__fedavg__a0.5-p42__s0`.

| Part | Meaning |
|---|---|
| `crc`, `pcam`, `k16` | dataset: CRC-VAL-HE-7K (nine tissue classes), PatchCamelyon on its official slide-disjoint partitions, colorectal texture tiles in eight classes (Kather et al. 2016) |
| `kan0` | KAN head with spline coefficients that start at zero, as in the paper |
| `kan` | first batch: coefficients that start at small random values (standard deviation 0.05). It was used to choose the momentum of batch normalisation and the strength of FedProx, and is given here in full |
| `dense1024`, `mlp572` | dense head of the baselines; MLP of the size of the KAN layers |
| `proj`, `proj_ln`, `spline` | parts of the head |
| `densenet121-dense1024`, `vgg19-dense1024` | other backbones with the dense head |
| `sl-none`, `sl-positional`, `sl-newhead`, `sl-permuted`, `sl-informed` | start: ImageNet weights; shared learning with the positional map, with a new output layer, with permuted output columns; from a source that had itself been started from the target |
| `-from-k16` | source other than the usual one (PCam for CRC, CRC for PCam) |
| `central3` | centralised training on the pooled patches, evaluated every three epochs |
| `a0.5`, `iid`, `hospital`, `p42` | Dirichlet concentration, equal clients, clients that are hospitals; seed of the client division |
| `bn0.999`, `bnfixed` | other momentum of batch normalisation than 0.9; fixed ImageNet statistics |

## Check the numbers (a minute)

```bash
pip install "numpy<2" scipy matplotlib
python 5_analyse.py        # every number of the paper for these runs; no images needed
python 6_tables.py         # Supplementary Tables S5 and S6 as LaTeX
python 7_figures.py        # Fig. 4 and Supplementary Figs. S1 and S2, written to analysis/
```

## Repeat a run (about 10 minutes after the downloads, no GPU)

```bash
bash start.sh              # environment, downloads (2.7 GB), data, then all runs, two at a time, into repeat/; stop it whenever you like
```

Compare `test_acc` and `history` in `repeat/runs/<name>/run.json` with the file of the same name in `out/runs/`. With the versions
in `run.json` and one thread the numbers agree exactly; with others, small differences are normal and can shift the round at which
training stops. One run only, after `start.sh` has prepared the data:

```bash
OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 env/bin/python 3_small_study.py run --data data --out repeat --groups ablation --limit 1
```

## What differs from the main experiments

* Data: see above. Patches of 96 x 96 pixels instead of 224 x 224.
* Batch normalisation: momentum 0.9 instead of the 0.999 that MobileNetV2 has in Keras, because a client makes only about 23 steps
  per round.
* Validation images are drawn within the classes of each client.
* Every seed uses its own source model; the paper takes the source of the seed with the median validation accuracy.
* SCAFFOLD: the control variate of a client is its mean gradient of the last round; the corrected gradient is passed to Adam.
* When and why the plan was changed during the work is written in `analysis_plan.txt` and in the head of `3_small_study.py`.

Data licences: CRC-VAL-HE-7K and the texture tiles, CC BY 4.0; PatchCamelyon as given in its Zenodo record.
