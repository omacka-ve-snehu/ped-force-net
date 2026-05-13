from pathlib import Path
import numpy as np
import random
import torch
import re
from data.scene_dataset import SceneDataset
from data.julich_dataset_loader import JulichDatasetLoader
from models.predictor import Predictor
from models.direct_net import DirectNet
from models.fusion_net import FusionNet
from models.social_force import SocialForce
from models.social_force_b160 import SocialForceB160
from entities.scene import Scene

def set_seed(seed: int) -> None:
    """Set deterministic random seeds for reproducibility."""
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)

def find_scenes(dataset_folder: str | Path):
    """
    Returns a dictionary of scene names and their corresponding dataset names and filepaths found in a dataset folder.
    A dataset folder may contain more nested dataset folders.
    """
    index = {}
    for filepath in Path(dataset_folder).rglob("*.txt"):
        scene_name = filepath.stem
        dataset_name = filepath.parent.name
        index[scene_name] = (dataset_name, filepath)
    return index

def dataset_index_from_scene_index(scene_index: dict):
    """
    Given a dictionary of scenes and their corresponding dataset names and filepaths, returns a dictionary indexed by
    dataset names
    """
    dataset_index = {}
    for scene_name, (dataset_name, filepath) in scene_index.items():
        if dataset_name not in dataset_index:
            dataset_index[dataset_name] = [(filepath, scene_name)]
        else:
            dataset_index[dataset_name].append((filepath, scene_name))
    return dataset_index

def resolve_scenes (
    dataset_folder: str | Path,
    val_scene_names: list[str],
    train_scene_names: list[str] = None,
    exclude: bool = False
):
    """Resolves scenes from a dataset folder, splitting them into training and validation scenes. If no train scenes
    are specified, all scenes found in dataset folder that aren't in val_scene_names will be considered as training
    scenes.

    Args:
        dataset_folder: Path to the dataset folder.
        val_scene_names: List of validation scene names.
        train_scene_names: List of training scene names.
        exclude: Whether to exclude scenes specified in train_scene_names.
    Returns:
        A tuple of train and validation dictionaries mapping keys to the corresponding list of scenes and their filepaths.
    """
    dataset_folder = Path(dataset_folder)
    scene_index = find_scenes(dataset_folder)

    if not scene_index:
        raise ValueError(f"No .txt scenes found in {dataset_folder}")

    val_scene_index = {}
    for scene_name in val_scene_names:
        if scene_name not in scene_index:
            raise ValueError(f"Validation scene {scene_name} not found in {dataset_folder}")
        val_scene_index[scene_name] = scene_index.pop(scene_name)

    if not train_scene_names:
        return dataset_index_from_scene_index(scene_index), dataset_index_from_scene_index(val_scene_index)

    train_patterns = [re.compile(p) if isinstance(p, str) else p for p in train_scene_names]

    train_scene_index = {}
    remaining_scenes = list(scene_index.keys())
    for scene_name in remaining_scenes:
        match = any(p.fullmatch(scene_name) for p in train_patterns)
        if match:
            if exclude:
                scene_index.pop(scene_name)
            else:
                train_scene_index[scene_name] = scene_index.pop(scene_name)

    if exclude:
        train_scene_index = scene_index

    return dataset_index_from_scene_index(train_scene_index), dataset_index_from_scene_index(val_scene_index)

def load_scene(
    dataset_folder: str | Path,
    scene_file: str,
    scene_name: str | None,
    metadata_path: str | Path = None,
    fdm_win_size: int = 20,
    rotate: float = 0.0,
    print_progress: bool = True
):
    """
    Load a scene JSON into a SceneDataset and approximate velocities.

    Args:
        dataset_folder: Path to dataset directory.
        scene_file: JSON file name (e.g., 'b160.json').
        scene_name: Optional scene name; defaults to stem of scene_file.
        metadata_path: Optional metadata path.
        fdm_win_size: Finite difference method window size.
        rotate: Rotation angle in degrees to rotate the scene by.
        print_progress: Print progress bar.

    Returns:
        (scene, dataset)
    """
    dataset_folder = Path(dataset_folder)
    scene_path = dataset_folder / scene_file

    if not scene_path.exists():
        raise FileNotFoundError(f"Scene file not found: {scene_path}")

    if not scene_name:
        scene_name = scene_path.stem  # filename without extension

    dataset = SceneDataset.from_loaders(
        [JulichDatasetLoader([(scene_path, scene_name)], metadata_path=metadata_path, rotate=rotate)],
        print_progress=print_progress
    )
    dataset = dataset.approximate_velocities(fdm_win_size, "backward", print_progress=print_progress)
    scene = next(iter(dataset.scenes.values()))

    return scene, dataset

def load_model(model_folder: str | Path, model_file: str, model_type: str, device: str = "cpu"):
    """
    Load a pedestrian prediction model by type and wrap it in a Predictor.

    Args:
        model_folder: Directory where model weights are stored.
        model_file: Weight file name.
        model_type: One of ['fusion_net', 'direct_net', 'social_force', 'social_force_b160'].
        device: 'cpu' or 'cuda'.

    Returns:
        Predictor instance wrapping the loaded model.
    """
    model_folder = Path(model_folder)
    model_path = model_folder / model_file

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    if model_type == "fusion_net":
        model = FusionNet.from_weight_file(str(model_path), device = device)
    elif model_type == "direct_net":
        model = DirectNet.from_weight_file(str(model_path), device = device)
    elif model_type == "social_force":
        model = SocialForce.from_weight_file(str(model_path), device = device)
    elif model_type == "social_force_b160":
        model = SocialForceB160.from_weight_file(str(model_path), device = device)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    return Predictor(model, device=device)

def parse_models_arg(models_arg: str) -> dict[str, Scene]:
    """
    Parse a comma-separated list like:
        'FusionNet:path1.json,DirectNet:path2.json'
    into:
        {'FusionNet': Scene(...), 'DirectNet': Scene(...)}
    """
    if not models_arg:
        raise ValueError("Missing --models or --compare_models argument.")

    out: dict[str, Scene] = {}
    parts = [p.strip() for p in models_arg.split(",") if p.strip()]

    for entry in parts:
        if ":" not in entry:
            raise ValueError(f"Malformed entry: '{entry}' (expected NAME:path.json)")
        name, path = entry.split(":", 1)
        name, path = name.strip(), path.strip()

        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Scene JSON not found: {p}")

        out[name] = Scene.from_json(str(p))

    if not out:
        raise ValueError("No valid models parsed from argument string.")

    return out
