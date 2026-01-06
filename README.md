# ped-force-net

Same interface as in:
https://github.com/koutefra/ped-force-net
**except** for training. 

## Training
Train either the **DirectForceNet** or **ForceFusionNet** model. 
When training, you can specify the folder from which the scenes should be taken, as well as which scenes
should be excluded with flag _--exclude_. Prediction steps replaced with prediction horizon (in seconds).

```bash
python src/train.py \
  --model_type fusion_net \
  --batch_size 64 \
  --epochs 5 \
  --pred_horizon 2.56 \
  --dataset_folder ./data/datasets \
  --device cuda
```

## Provided weights in the ./data/weights folder
* **fusion_net_01** 
    - trained on the Caserne bottleneck dataset
    - parameters taken from the paper with prediction horizon equal to 2.56 seconds
* **fusion_net_02**
    - same as fusion_net_01 with pred_horizon = 3.0 seconds
* **fusion_net_03**
    - same as fusion_net_02 with pred_horizon = 1.96 seconds
* **fusion_net_04**
    - trained on both Caserne and Hermes datasets
    - parameters taken from the paper, but prediction horizon was set to 2.56 seconds
    - weights of epoch 5
* **fusion_net_05**
    - trained on the Caserne dataset
    - prediction horizon set to 2.56 seconds with data augmentation (trajectory rotation)
* **fusion_net_06**
    - trained on Caserne and Hermes datasets (excluding newly added bo scenes)
    - prediction horizon set to 2.56 seconds with data augmentation
    - weights of epoch 4