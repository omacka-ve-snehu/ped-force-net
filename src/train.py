import argparse
import torchmetrics
import os
import datetime
import re
import sys
import torch
import numpy as np
import utils.config as config
from data.scene_dataset import SceneDataset
from data.julich_dataset_loader import JulichDatasetLoader
from models.direct_net import DirectNet
from models.fusion_net import FusionNet
from models.predictor import Predictor
from evaluation.evaluator import Evaluator
from utils.io_utils import resolve_scenes

parser = argparse.ArgumentParser()
parser.add_argument("--model_type", required=True, type=str, help="Type of model to use (e.g., direct_net).")
parser.add_argument("--batch_size", required=True, type=int, default=64, help="Batch size for training.")
parser.add_argument("--epochs", required=True, type=int, default=5, help="Number of training epochs.")
parser.add_argument("--lr", "--learning_rate", required=False, type=float, default=1e-3, help="Learning rate for the optimizer.")
parser.add_argument("--hidden_dims", required=False, type=lambda x: tuple([list(map(int, y.split(','))) for y in x.split('-')]), default=([512], [512, 256]),
                    help="Hidden layer dimensions for the feature MLP and the model MLP respectively, separated by a dash as a comma-separated list  (e.g., 512-512,256).")
parser.add_argument("--pred_horizon", required=True, type=float, default=0.5, help="Duration of the prediction horizon in seconds.")
parser.add_argument("--dropout", required=False, type=float, default=0.0, help="Dropout rate for the model.")
parser.add_argument("--batch_norm", action="store_true", help="Batch normalization for the model.")
parser.add_argument("--dataset_folder", type=str, default="./data/datasets/julich_bottleneck_caserne",
                    help="Path to the dataset folder.")
parser.add_argument("--train_scenes", required=False, type=lambda x: x.strip('[]').split(','),
                    help="Training scenes as a comma-separated list (e.g., b090,b100) or a regular expression (eg., b.*).")
parser.add_argument("--exclude", action='store_true', help="Listed training scenes will be excluded")
parser.add_argument("--val_scenes", required=False, type=lambda x: x.strip('[]').split(','),
                    help="Validation scenes as a comma-separated list (e.g., b160).")
parser.add_argument("--fdm_win_size", required=False, type=int, default=20, help="Window size for FDM (Feature Descriptor Matrix).")
parser.add_argument("--sampling_step", required=False, type=int, default=1, help="Sampling step size.")
parser.add_argument("--seed", default=21, type=int, help="Random seed.")
parser.add_argument("--device", default="cpu", type=str, help="Device to use (e.g., 'cpu', 'cuda').")
parser.add_argument("--threads", default=torch.get_num_threads(), type=int, help="Maximum number of threads to use.")
parser.add_argument("--redirect_output", action="store_true", help="Redirect stdout and stderr to a file if set.")
parser.add_argument("--num_workers", required=False, type=int, default=0, help="Number of processes to use during data loading.")
parser.add_argument("--prefetch_factor", required=False, type=int, help="Number of prefetched batches for dataloader.")
parser.add_argument("--data_augmentation", required=False, type=int, default=0,
                    help="Creates random rotation and flips of samples during training, accepts integer values: \
                        0 - no augmentation, 1 - randomly rotates and/or flips original data, 2 = doubles the amount of (augmented) data, etc.")
parser.add_argument("--torch_compile", action="store_true", help="Use torch.compile to speed up the training.")
parser.add_argument("--collision_penalty", required=False, nargs=2, type=float, default=None, metavar=("agent_coll_thr", "obs_coll_thr"),
                    help="Add collision penalty to training loss during training. Pass the agent collision threshold and obstacle collision threshold.")
parser.add_argument("--collision_weight", required=False, type=float, default=1.0, help="Weigh the collision penalty.")
parser.add_argument("--feature_dropout", required=False, type=float, default=0.0)
parser.add_argument("--layer_norm", action="store_true")
parser.add_argument("--logdir", required=False, type=str)
obs_group = parser.add_mutually_exclusive_group(required=False)
obs_group.add_argument("--static_obs_fts", required=False, type=int, default=None)
obs_group.add_argument("--dynamic_obs_fts", required=False, type=int, default=30)

def main(args: argparse.Namespace) -> None:
    if args.threads:
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(args.threads)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if os.name == "nt":  # if on windows set spawn, else fork for starting new subprocesses
        torch.multiprocessing.set_start_method("spawn", force=True)

    if args.torch_compile and torch.cuda.get_device_capability() >= (7, 0):
        config.TORCH_COMPILE = True
        torch.set_float32_matmul_precision("high")

    log_args = {
        k: v for k, v in vars(args).items() 
        if k not in ["train_scenes", "val_scenes"]
    }    

    args_str = ",".join((
        "{}={}".format(re.sub("(.)[^_]*_?", r"\1", k), v) 
        for k, v in sorted(log_args.items())
    ))

    if not args.logdir:
        args.logdir = os.path.join("logs", "{}-{}-{}".format(
            os.path.basename(globals().get("__file__", "notebook")),
            datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S"),
            args_str
        ))
    os.makedirs(args.logdir, exist_ok=True)
    if args.redirect_output:
        log_file_path = os.path.join(args.logdir, "training_info.txt")
        sys.stdout = open(log_file_path, "w")
        sys.stderr = sys.stdout

    train_dataset_index, val_dataset_index = resolve_scenes(args.dataset_folder, args.val_scenes, args.train_scenes, args.exclude)

    train_loaders = []
    val_loaders = []
    for dataset_name, scenes in train_dataset_index.items():
        train_loaders.append(JulichDatasetLoader(scenes, dataset_name))
    for dataset_name, scenes in val_dataset_index.items():
        val_loaders.append(JulichDatasetLoader(scenes, dataset_name))

    train_dataset = SceneDataset.from_loaders(train_loaders, not args.redirect_output)
    val_dataset = SceneDataset.from_loaders(val_loaders, not args.redirect_output)

    train_dataset = train_dataset.approximate_velocities(args.fdm_win_size, "backward", not args.redirect_output)
    val_dataset = val_dataset.approximate_velocities(args.fdm_win_size, "backward", not args.redirect_output)

    metrics = {
        'MAE_all': torchmetrics.MeanAbsoluteError(),
        'MAE_fst': Evaluator.OneStepMAE(0),
        'MAE_trd': Evaluator.OneStepMAE(2),
        'MaxErr_fst': Evaluator.OneStepMaxError(0),
        'MaxErr_trd': Evaluator.OneStepMaxError(2),
    }

    if args.model_type == 'direct_net' or args.model_type == 'fusion_net':
        individual_features_dim = 5
        interaction_features_dim = 5
        obstacle_features_dim = args.static_obs_fts * 3 if args.static_obs_fts else 9
        obs_resolution = args.static_obs_fts if args.static_obs_fts else args.dynamic_obs_fts
        model_class = DirectNet if args.model_type == 'direct_net' else FusionNet
        model = model_class(
            individual_fts_dim=individual_features_dim,
            interaction_fts_dim=interaction_features_dim,
            obstacle_fts_dim=obstacle_features_dim,
            hidden_dims=args.hidden_dims,
            dropout=args.dropout,
            batch_norm=args.batch_norm,
            feature_dropout=args.feature_dropout,
            layer_norm=args.layer_norm,
            static_obs_fts=args.static_obs_fts,
            obs_resolution=obs_resolution,
        )
    else:
        raise ValueError(f'No such model {args.model_type}')

    model.keras_init(model)
    predictor = Predictor(
        model=model,
        device=args.device,
        batch_size=args.batch_size,
        logdir_path=args.logdir
    )
    predictor.train(
        train_dataset.scenes,
        val_dataset.scenes,
        pred_horizon=args.pred_horizon,
        learning_rate=float(args.lr),
        epochs=args.epochs,
        augmentation=args.data_augmentation,
        metrics=metrics,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        coll_weight=args.collision_weight,
        collision_penalty=args.collision_penalty is not None,
        agent_coll_thr=args.collision_penalty[0] if args.collision_penalty is not None else 0.0,
        obstacle_coll_thr=args.collision_penalty[1] if args.collision_penalty is not None else 0.0,
        print_progress=not args.redirect_output
    )

if __name__ == "__main__":
    main(parser.parse_args([] if "__file__" not in globals() else None))
