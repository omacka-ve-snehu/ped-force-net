import json
import math
from pathlib import Path
from data.base_loader import BaseLoader
from entities.vector2d import Point2D
from collections import defaultdict, OrderedDict
from entities.scene import Scene, Scenes
from entities.person import Person
from entities.obstacle import LineObstacle
from entities.frame import Frames, Trajectories, Trajectory
from tqdm import tqdm

class JulichDatasetLoader(BaseLoader):
    def __init__(self, paths_and_names = None, dataset_name: str = "", rotate: float = 0.0):
        self.paths_and_names = paths_and_names
        self.dataset_name = dataset_name
        self.scene_metadata = {}
        self.rotate = rotate * math.pi / 180
        if paths_and_names:
            path, _ = paths_and_names[0]
            dataset_path = Path(path).parent
            if dataset_name == "": self.dataset_name = dataset_path.name
            self.metadata = self.load_metadata(dataset_path)

    def add(self, paths_and_names: list[tuple[str, str]]):
        self.paths_and_names.extend(paths_and_names)
        if not self.dataset_name:
            path, _ = paths_and_names[0]
            dataset_path = Path(path).parent
            self.dataset_name = dataset_path.name
            self.metadata = self.load_metadata(path)
        return self

    @staticmethod
    def load_metadata(path: str | Path) -> dict:
        metadata_path = Path(path)/"metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"No metadata file found at {path}")
        metadata = {}
        with open(metadata_path, 'r') as file:
            metadata = json.load(file)
        return metadata

    @staticmethod
    def parse_file(path: str) -> list[tuple[int, int, float, float]]:
        parsed_data = []
        with open(path, 'r') as file:
            for line in file:
                parts = line.strip().split()
                person_id = int(parts[0])
                frame_number = int(parts[1])
                position_y = float(parts[2])
                position_x = float(parts[3])
                parsed_data.append((person_id, frame_number, position_x, position_y))
        return parsed_data

    @staticmethod
    def parse_point_string(point_str: str) -> Point2D:
        coords = point_str.strip("()").split(',')
        return Point2D(float(coords[1]), float(coords[0]))

    @staticmethod
    def parse_bounding_box(bounding_box_str: str, rotate: float) -> tuple[Point2D, Point2D]:
        points = bounding_box_str.strip("()").split("), (")
        p1 = JulichDatasetLoader.parse_point_string(points[0])
        p2 = JulichDatasetLoader.parse_point_string(points[1])
        p3 = Point2D(p1.x, p2.y).rotate(rotate)
        p4 = Point2D(p2.x, p1.y).rotate(rotate)
        p1 = p1.rotate(rotate)
        p2 = p2.rotate(rotate)
        return (Point2D(min(p1.x, p2.x, p3.x, p4.x), min(p1.y, p2.y, p3.y, p4.y)),
                Point2D(max(p1.x, p2.x, p3.x, p4.x), max(p1.y, p2.y, p3.y, p4.y)))

    @staticmethod
    def parse_polygon_string(polygon_str: str) -> list[list[Point2D]]:
        def parse_coordinates(coord_str: str) -> list[Point2D]:
            coord_pairs = coord_str.strip("()").split(", ")
            points = [Point2D(float(y), float(x)) for x, y in (pair.split() for pair in coord_pairs)]
            return points
        ring_strs = polygon_str.replace("POLYGON ((", "").replace("))", "").split("), (")
        rings = [parse_coordinates(ring) for ring in ring_strs]
        return rings

    @staticmethod
    def _load_frames(
            path: str,
            boundaries: list[list[Point2D]],
            goal: Point2D,
            scale_conversion: float,
            rotate: float
    ) -> Frames:
        parsed_file = JulichDatasetLoader.parse_file(path)

        trajectories_raw = defaultdict(lambda: OrderedDict())
        for person_id, frame_number, x, y in parsed_file:
            trajectories_raw[person_id][frame_number] = Person(
                id=person_id,
                position=Point2D(x=x * scale_conversion, y=y * scale_conversion).rotate(rotate),
                goal=goal.rotate(rotate)
            )
        trajectories = Trajectories({k: Trajectory(person_id=k, records=v) for k, v in trajectories_raw.items()})
        frame_numbers = list(sorted(set([f_num for t in trajectories.values() for f_num in t.records.keys()])))

        obstacles = [
            LineObstacle(p1=obstacle[i].rotate(rotate), p2=obstacle[i + 1].rotate(rotate))
            for obstacle in boundaries
            for i in range(len(obstacle) - 1)
        ]
        obstacles_dict = {f_num: obstacles for f_num in frame_numbers}

        return Frames.from_trajectories(trajectories, obstacles_dict)

    def load(self, print_progress: bool = True) -> Scenes:
        if len(self.paths_and_names) == 0:
            return {}
        scenes = {}
        for path, name in tqdm(
                self.paths_and_names,
                desc=f"Loading scenes for {self.dataset_name} dataset...",
                disable=not print_progress):
            scene_metadata = self.metadata[name]

            boundaries = JulichDatasetLoader.parse_polygon_string(scene_metadata["boundaries"])
            goal_position = JulichDatasetLoader.parse_point_string(scene_metadata["goal_position"])
            scale_conversion = float(scene_metadata["scale_conversion"])
            bounding_box = JulichDatasetLoader.parse_bounding_box(scene_metadata["bounding_box"], self.rotate)
            frame_step = int(scene_metadata["frame_step"])
            fps = float(scene_metadata["fps"])

            scene = Scene(
                id=f"{self.dataset_name}_{name}",
                frames=JulichDatasetLoader._load_frames(path, boundaries, goal_position, scale_conversion, self.rotate),
                bounding_box=bounding_box,
                frame_step=frame_step,
                fps=fps
            )
            scenes[scene.id] = scene
        return Scenes(scenes)