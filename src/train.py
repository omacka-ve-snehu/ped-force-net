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
        train_loaders.append(JulichDatasetLoader(scenes, dataset_name=dataset_name))
    for dataset_name, scenes in val_dataset_index.items():
        val_loaders.append(JulichDatasetLoader(scenes, dataset_name=dataset_name))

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
    parser = argparse.ArgumentParser(
        description="Train DirectForceNet and FusionForceNet",
        formatter_class=argparse.RawTextHelpFormatter
    )

    core_group = parser.add_argument_group("Core Training Arguments")
    core_group.add_argument("--model_type", required=True, type=str,
                            help="Type of model to use (e.g., 'direct_net', 'fusion_net').")
    core_group.add_argument("--batch_size", required=True, type=int, default=64,
                            help="Batch size for training. (default: 64)")
    core_group.add_argument("--epochs", required=True, type=int, default=5,
                            help="Number of training epochs. (default: 5)")
    core_group.add_argument("--pred_horizon", required=True, type=float, default=1.0,
                            help="Duration of the prediction horizon in seconds. (default: 1.0)")

    model_group = parser.add_argument_group("Model Architecture")
    model_group.add_argument("--hidden_dims", required=False,
                             type=lambda x: tuple([list(map(int, y.split(','))) for y in x.split('-')]),
                             default=([512], [512, 256]),
                             help="Hidden layer dimensions for the Feature MLP and Model MLP, separated by a dash.\n"
                                  "Format: <feature_mlp_dims>-<model_mlp_dims>\n"
                                  "Example: '512-512,256' -> Feature MLP: [512], Model MLP: [512, 256]. (default: 512-512,256)")
    model_group.add_argument("--dropout", required=False, type=float, default=0.5,
                             help="Dropout rate for the model. (default: 0.5)")

    opt_group = parser.add_argument_group("Optimization & Loss")
    opt_group.add_argument("--lr", "--learning_rate", required=False, type=float, default=1e-3,
                           help="Learning rate for the optimizer. (default: 1e-3)")
    opt_group.add_argument("--collision_penalty", required=False, nargs=2, type=float, default=None,
                           metavar=("AGENT_THR", "OBS_THR"),
                           help="Add collision penalty to training loss.\n"
                                "Requires two floats: <agent_collision_threshold> <obstacle_collision_threshold>")
    opt_group.add_argument("--collision_weight", required=False, type=float, default=1.0,
                           help="Weight multiplier for the collision penalty. (default: 1.0)")

    data_group = parser.add_argument_group("Data & Scenes")
    data_group.add_argument("--dataset_folder", type=str, default="./data/datasets/...",
                            help="Path to the dataset folder. (default: ./data/datasets/...)")
    data_group.add_argument("--train_scenes", required=False, type=lambda x: x.strip('[]').split(','),
                            help="Training scenes as a comma-separated list (e.g., 'b090,b100')\n"
                                 "or a regex (e.g., 'ko.*,ao.*').")
    data_group.add_argument("--exclude", action='store_true',
                            help="If set, the listed --train_scenes will be excluded instead of included.")
    data_group.add_argument("--val_scenes", required=False, type=lambda x: x.strip('[]').split(','),
                            help="Validation scenes as a comma-separated list (e.g., 'b160')")
    data_group.add_argument("--data_augmentation", required=False, type=int, default=0,
                            help="Data augmentation intensity (random rotations/flips):\n"
                                 "  0 - No augmentation (default)\n"
                                 "  1 - Randomly modifies original data\n"
                                 "  2 - Doubles dataset size with augmented copies\n"
                                 "  N - The dataset is N-times bigger with augmented copies.")
    data_group.add_argument("--fdm_win_size", required=False, type=int, default=4,
                            help="Window size for FDM (Finite Difference Method). (default: 4)")

    # --- Obstacle Features ---
    obs_group = parser.add_mutually_exclusive_group(required=False)
    obs_group.add_argument("--static_obs_fts", required=False, type=int, default=None, metavar="N_CONES",
                           help="[Obstacle Rep.] Use vision cones representation with N_CONES.")
    obs_group.add_argument("--dynamic_obs_fts", required=False, type=int, default=30, metavar="N_POINTS",
                           help="[Obstacle Rep.] Use obstacle truncation representation with N_POINTS. (default: 30)")

    # --- Execution & Logging ---
    exec_group = parser.add_argument_group("Execution & Logging")
    exec_group.add_argument("--device", default="cpu", type=str,
                            help="Device to use (e.g., 'cpu', 'cuda'). (default: cpu)")
    exec_group.add_argument("--threads", default=torch.get_num_threads(), type=int,
                            help="Maximum number of threads to use. (default: torch default)")
    exec_group.add_argument("--num_workers", required=False, type=int, default=0,
                            help="Number of subprocesses to use for data loading. (default: 0)")
    exec_group.add_argument("--prefetch_factor", required=False, type=int,
                            help="Number of prefetched batches per worker.")
    exec_group.add_argument("--torch_compile", action="store_true",
                            help="Use torch.compile to speed up training (requires Turing/Ampere+ GPU).")
    exec_group.add_argument("--seed", default=21, type=int,
                            help="Random seed for reproducibility. (default: 21)")
    exec_group.add_argument("--logdir", required=False, type=str,
                            help="Directory for storing weights and training info. (default: auto-generated)")
    exec_group.add_argument("--redirect_output", action="store_true",
                            help="Redirect stdout and stderr to 'training_info.txt' in the log directory.")
    main(parser.parse_args())
