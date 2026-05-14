# ped-force-net

Original code available from: 
https://github.com/koutefra/ped-force-net

To begin, ensure you are currently in the directory `ped-force-net/`. Start by creating and activating an environment:

```bash
conda env create -f environment.yml
conda activate ped-force-net
```

## Datasets and Model Weights

The datasets Caserne and Hermes are stored in their respective folders `/julich_bottleneck_caserne` and 
`/julich_hermes`. Each dataset folder is accompanied by a `.json` file which specifies scene metadata such 
as frame rate, bounding box, obstacles, etc.

The model weights are stored in the `data/weights` folder. They are divided into subfolders by their training datasets. 
Except for models trained on the Caserne dataset, all have been trained with and without collision penalty for comparison. 
For each evaluated model, the weights from the best epoch were selected (largely based on ADE/FDE scores). 

These are as follows:
```
caserne/
    dfn.pth     - epoch 5
    ffn.pth     - epoch 5
dataset_a/
    dfn.pth     - epoch 4
    dfn_col.pth - epoch 5
    ffn.pth     - epoch 4
    ffn_col.pth - epoch 5
dataset_b/
    dfn.pth     - epoch 8
    dfn_col.pth - epoch 8
    ffn.pth     - epoch 6
    ffn_col.pth - epoch 3
```

## Training
Training can be executed via the following command:

```bash
python src/train.py \
  --model_type fusion_net \
  --batch_size 64 \
  --hidden_dims 256,128,64-1024,512,256,128 \
  --epochs 5 \
  --pred_horizon 1.28 \
  --dataset_folder ./data/datasets/julich_bottleneck_caserne \
  --device cuda
```

To display all available options and their use, run:

```bash
python src/train.py --help
```

## Evaluation

Evaluation is done primarily in jupyter notebooks, a tutorial notebook is in the `/notebooks` folder.

## Visualization

To open the visualizer app, run `python src/visualizer.py`.

![Default View](imgs/default.png)

In the settings tab, the user can specify the settings for scene loading (FDM window size and rotation) and 
simulation (goal radius and whether to store visibility information). The user can load a scene, a model and run the 
simulation.

![Loaded Scene and Model](imgs/loaded.png)

The visualizer offers a timeline for scrubbing, shows where the GT and predictions end. During the playback, the user
has the option to filter by pedestrian IDs to see their trajectory, and visibility (if computed).

![Filtering a Pedestrian](imgs/filtering.png)

Two models can be loaded at once for comparison. The visualizer can display an overlay frame, effectively allowing for
comparison between model vs. model/GT vs. model, at the same time.

![Active and Overlay Frames](imgs/two_models.png)
