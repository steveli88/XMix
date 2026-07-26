# XMix

Official PyTorch implementation of **XMix: Combating Extremely Noisy Labels via
Local Smoothness in Self-Supervised Feature Space**.

XMix incorporates cluster priors from a self-supervised feature space into a
robust noisy-label training pipeline. The repository contains training
entry points for CIFAR-10/100, CIFAR-N, ANIMAL-10N, and Clothing1M.

## Installation

Python 3.9 or newer is recommended. Create and activate a Conda environment,
then install PyTorch for your CUDA version and the remaining dependencies:

```bash
conda create -n xmix python=3.9 -y
conda activate xmix
pip install -r requirements.txt
```

The training programs require an NVIDIA GPU.

## Data and feature files

Datasets, checkpoints, pretrained weights, nearest-neighbor graphs, and
self-supervised feature/cluster tensors are intentionally excluded from Git.

- CIFAR-10/100 are downloaded automatically to `data/` when no `--data_path` is
  supplied.
- Download CIFAR-N annotations from the
  [CIFAR-N repository](https://github.com/UCSC-REAL/cifar-10-100n) and pass the
  annotation file with `--noise_path`.
- Supply ANIMAL-10N and Clothing1M roots with `--data_path`.
- Supply the cluster-assignment tensor used by XMix with `--cluster_file`.

Cluster tensors are expected to be PyTorch `.pt` files containing the cluster
assignment for each training example. Their ordering must match the dataset
loader's training-example ordering.

## Training

For example, run CIFAR-10 with 90% symmetric label noise:

```bash
python train_xmix.py \
  --dataset cifar10 \
  --num_class 10 \
  --noise_mode sym \
  --noise_rate 0.9 \
  --batch_size 256 \
  --cosine \
  --rho_range 0.19,0.19 \
  --tau 0.99 \
  --pretrain_ep 10 \
  --cluster_prior_epoch 100 \
  --start_expand 450 \
  --cluster_file /path/to/cifar10_cluster_assignments.pt
```

Additional experiment commands are in [`scripts/`](scripts/). Run them from the
repository root. Each command may need its `--cluster_file`, `--noise_path`, or
`--data_path` adjusted to match locally downloaded artifacts.

Entry points:

- `train_xmix.py`: CIFAR-10/100, synthetic noise, and CIFAR-N
- `train_xmix_knn.py`: nearest-neighbor variant; expects
  `<dataset>_10_nn.pt` and `<dataset>_20_nn.pt` in the working directory
- `train_xmix_animal10n.py`: ANIMAL-10N
- `train_xmix_clothing1m.py`: Clothing1M
- `sample_clothing1m.py`: generate the balanced 42k Clothing1M label list

Training logs and model artifacts are written under `checkpoint/`.

## Citation

Citation details will be added when the XMix paper is publicly available.

## Acknowledgements

This implementation is based on
[ProMix](https://github.com/Justherozen/ProMix), the IJCAI 2023 method
“ProMix: Combating Label Noise via Maximizing Clean Sample Utility,” and
[DivideMix](https://github.com/kiwoongpark/dividemix), the ICML 2020 method
“DivideMix: Learning with Noisy Labels as Semi-Supervised Learning.”

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file
for details.
