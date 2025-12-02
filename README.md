# ped-force-net

Same interface as in:
https://github.com/koutefra/ped-force-net
**except** for training. 

## Training
Train either the **DirectForceNet** or **ForceFusionNet** model. 
When training, you can specify the folder from which the scenes should be taken, as well as which scenes
should be excluded with flag --exclude.

```bash
python src/train.py \
  --model_type fusion_net \
  --batch_size 64 \
  --epochs 5 \
  --pred_steps 32 \
  --dataset_folder ./data/datasets \
  --device cuda
```

## Provided weights in the ./data/weights folder
* **fusion_net_ref**
    - referential model, originally provided in the repository
* **fusion_net_01** 
    - trained on the Caserne bottleneck dataset
    - parameters taken from the paper
* **fusion_net_02**
    - trained on both the Caserne and the Hermes datasets
    - parameters taken from the paper (crucially, prediction steps = 32, which is 2 seconds for the Hermes dataset)
    - weights of epoch 5
* **fusion_net_03**
    - same as fusion_net_02, except the weights are from epoch 2
* **fusion_net_04**
    - trained on both the Caserne and the Hermes datasets
    - parameters taken from the paper, but prediction steps were set to 8 (0.5 seconds)
    - weights of epoch 5
* **fusion_net_05**
    - same as fusion_net_04, except the weights are from epoch 2

## Results
The results contain mainly video of simulations for scenes representative of every scnenario:
* **b160** - Caserne dataset
* **ao-360-400** - Hermes bottleneck dataset
* **eo-300-100-300** - Hermes corner dataset
* **uo-240-300-300** - Hermes corridor dataset_folder

Models fusion_net 01, 02, 03 were trained on the Julich Caserne dataset, where fps was set to 12.5 (which is incorrect) - that has
been fixed in the code, but when predicting on Caserne scenes, these models will produce incorrect predictions.  
The 'ao' scenes are likely the cause behind the models bad behaviour in later epochs. 