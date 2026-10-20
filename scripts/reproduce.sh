#!/usr/bin/env bash
set -e
ROOT=${ROOT:-data}

python train.py --root "$ROOT" --dataset cifar10 cifar100 tiny_imagenet --model dahanet doa local local_aux baseline --seed 0 1 2
python train.py --root "$ROOT" --dataset cifar10 cifar100 --model linear --seed 0 1 2
python train.py --root "$ROOT" --dataset tiny_imagenet --model linear --seed 0 1 2
python train.py --root "$ROOT" --dataset cifar10 cifar100 tiny_imagenet --model se cbam --seed 0 1 2
python train.py --root "$ROOT" --dataset mnist --model dahanet --seed 0 1 2
python train.py --root "$ROOT" --dataset cifar10 cifar100 tiny_imagenet --seed 0 1 2 \
    --model resnet18 mobilenetv2_100 mobilenetv3_small_100 efficientnet_b0 mobilevit_xs shufflenet_v2_x1_0

python train.py --root "$ROOT" --dataset flowers102 brain_mri chest_ct --seed 0 1 2 \
    --model dahanet_s dahanet resnet18 mobilenetv2_100 mobilenetv3_small_100 efficientnet_b0 mobilevit_xs shufflenet_v2_x1_0

sel() { python train.py --root "$ROOT" --out runs/selection --val-only --seed 0 "$@"; }
sel --dataset chest_ct --model dahanet --tag long --epochs 300
sel --dataset chest_ct --model dahanet --tag lr2x --epochs 150 --lr 1e-3
sel --dataset chest_ct --model dahanet --tag long_lr2x --epochs 300 --lr 1e-3
sel --dataset chest_ct --model dahanet_s --tag base --epochs 150
sel --dataset chest_ct --model dahanet_s --tag long --epochs 300
sel --dataset brain_mri --model dahanet --tag long --epochs 200 --patience 40
sel --dataset brain_mri --model dahanet --tag lr2x --epochs 100 --patience 25 --lr 2e-3
sel --dataset brain_mri --model dahanet --tag long_lr2x --epochs 200 --patience 40 --lr 2e-3
sel --dataset brain_mri --model dahanet_s --tag base --epochs 100 --patience 25
sel --dataset brain_mri --model dahanet_s --tag long --epochs 200 --patience 40
sel --dataset flowers102 --model dahanet --tag long --epochs 400
sel --dataset flowers102 --model dahanet --tag lr2x --epochs 200 --lr 2e-3
sel --dataset flowers102 --model dahanet --tag long_lr2x --epochs 400 --lr 2e-3
sel --dataset flowers102 --model dahanet_s --tag base --epochs 200
sel --dataset flowers102 --model dahanet_s --tag long --epochs 400

python analyze.py summary
python analyze.py macs
python analyze.py thresholds
python analyze.py sweep --root "$ROOT" --datasets cifar10 cifar100 tiny_imagenet
python analyze.py figures
python analyze.py gradcam --root "$ROOT" --datasets cifar10 --samples 6
python analyze.py gradcam --root "$ROOT" --datasets brain_mri --samples 3
python analyze.py latency --root "$ROOT" --datasets cifar100 --models local dahanet mobilevit_xs efficientnet_b0 resnet18
python analyze.py latency --root "$ROOT" --datasets brain_mri --models local_s dahanet_s mobilevit_xs efficientnet_b0 resnet18
python analyze.py external --root "$ROOT"
