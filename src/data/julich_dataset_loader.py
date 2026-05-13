import json
import math
from pathlib import Path
from data.base_loader import BaseLoader
from entities.vector2d import Point2D, Line2D
from collections import defaultdict, OrderedDict
from entities.scene import Scene, Scenes
from entities.person import Person
from entities.obstacle import LineObstacle
from entities.frame import Frames, Trajectories, Trajectory
from tqdm import tqdm

class JulichDatasetLoader(BaseLoader):
    """Creates Scenes instances from loading .txt trajectory data and .json metadata for each scene.

    Attributes:
        paths_and_names: List of tuples (filepath, scene name).
        dataset_name: Name of the dataset.
        metadata: Metadata containing additional information besides trajectories.
        rotate: Angle in degrees by which the scenes will be rotated.
    """
    def __init__(
        self,
        paths_and_names: list[tuple[Path, str]] = None,
        metadata_path: Path | str = None,
        dataset_name: str = "",
        rotate: float = 0.0
    ):
        self.paths_and_names = paths_and_names
        self.dataset_name = dataset_name
        self.rotate = rotate * math.pi / 180
        if metadata_path is not None or paths_and_names:
            path, _ = paths_and_names[0]
            dataset_path = Path(path).parent
            if dataset_name == "": self.dataset_name = dataset_path.name
            self.metadata = self.load_metadata(dataset_path if metadata_path is None else metadata_path)

    @staticmethod
    def load_metadata(metadata_path: str | Path) -> dict:
        """If no metadata file was specified, tries to recover generic metadata.json file from the dataset folder."""
        if not Path(metadata_path).is_file():
            metadata_path = Path(metadata_path)/"metadata.json"
            if not metadata_path.is_file():
                raise FileNotFoundError(f"No metadata file found at {metadata_path}")

        metadata = {}
        with open(metadata_path, 'r') as file:
            metadata = json.load(file)
        return metadata

    @staticmethod
    def parse_file(path: str, scale_conversion: float) -> list[tuple[int, int, float, float]]:
        """Parses trajectory file. Expects format: person_id frame_number x y."""
        parsed_data = []
        with open(path, 'r') as file:
            for line in file:
                parts = line.strip().split()
                person_id = int(parts[0])
                frame_number = int(parts[1])
                position_x = float(parts[2]) * scale_conversion
                position_y = float(parts[3]) * scale_conversion
                parsed_data.append((person_id, frame_number, position_x, position_y))
        return parsed_data

    @staticmethod
    def parse_point_string(point_str: str) -> Point2D:
        """Parses point string. Expects format (x, y)."""
        coords = point_str.strip(" ()").split(",")
        return Point2D(float(coords[0]), float(coords[1]))

    @staticmethod
    def parse_bounding_box(bounding_box_str: str, rotate: float) -> tuple[Point2D, Point2D]:
        """Parses bounding box string. Expects format ((x, y), (x, y))."""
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
    def parse_goal_string(goal_str: str, rotate: float) -> Line2D:
        """
        Parses goal string, which can be specified by a point or a tuple of points.
        Expects format (x, y)/((x, y), (x, y)).
        """
        goal_stripped = goal_str.strip("()").split(",")
        if len(goal_stripped) == 2:
            p = Point2D(float(goal_stripped[0]), float(goal_stripped[1])).rotate(rotate)
            return Line2D(p, p)
        goal_stripped = goal_str.strip("()").split("), (")
        p1 = JulichDatasetLoader.parse_point_string(goal_stripped[0]).rotate(rotate)
        p2 = JulichDatasetLoader.parse_point_string(goal_stripped[1]).rotate(rotate)
        return Line2D(p1, p2)

    @staticmethod
    def parse_goals_string(goals_str: str, rotate: float) -> list[Line2D]:
        """Parses string containing all goals. Expects format (goal_string, goal_string,...)"""
        goals_stripped = goals_str.split(")), ((")
        return [JulichDatasetLoader.parse_goal_string(goal, rotate) for goal in goals_stripped]

    @staticmethod
    def get_closest_goals(positions: dict[int, Point2D], goals: list[Line2D]) -> dict[int, Line2D]:
        """Finds goal positions of each person by finding the closest goal to their last position."""
        person_goals = dict()
        for person_id, last_position in positions.items():
            best_goal = goals[0]
            min_dist = goals[0].dist(last_position)
            for goal in goals[1:]:
                dist = goal.dist(last_position)
                if dist < min_dist:
                    best_goal = goal
                    min_dist = dist
            person_goals[person_id] = best_goal
        return person_goals

    @staticmethod
    def parse_polygon_string(polygon_str: str) -> list[list[Point2D]]:
        """Parses a polygon string. Expects WKT format."""
        def parse_coordinates(coord_str: str) -> list[Point2D]:
            coord_pairs = coord_str.strip("()").split(", ")
            points = [Point2D(float(x), float(y)) for x, y in (pair.split() for pair in coord_pairs)]
            return points
        ring_strs = polygon_str.replace("POLYGON ((", "").replace("))", "").split("), (")
        rings = [parse_coordinates(ring) for ring in ring_strs if ring]
        return rings

    @staticmethod
    def _load_frames(
        path: str | Path,
        boundaries: list[list[Point2D]],
        goals: list[Line2D],
        scale_conversion: float,
        rotate: float,
        frame_step: int = 1
    ) -> Frames:
        """Creates Frames instance from loaded trajectories and related metadata."""
        parsed_file = JulichDatasetLoader.parse_file(path, scale_conversion)
        parsed_file.sort(key=lambda item: (item[0], item[1]))

        last_positions = {item[0]: Point2D(item[2], item[3]).rotate(rotate) for item in parsed_file}
        person_goals = JulichDatasetLoader.get_closest_goals(last_positions, goals)

        trajectories_raw = defaultdict(lambda: OrderedDict())
        for person_id, frame_number, x, y in parsed_file:
            trajectories_raw[person_id][frame_number] = Person(
                id=person_id,
                position=Point2D(x=x, y=y).rotate(rotate),
                goal=person_goals[person_id]
            )
        trajectories = Trajectories({k: Trajectory(person_id=k, records=v) for k, v in trajectories_raw.items()})

        min_frame = min(item[1] for item in parsed_file)
        max_frame = max(item[1] for item in parsed_file)
        frame_numbers = list(range(min_frame, max_frame + 1, frame_step))
        obstacles = [
            LineObstacle(p1=obstacle[i].rotate(rotate), p2=obstacle[i + 1].rotate(rotate))
            for obstacle in boundaries
            for i in range(len(obstacle) - 1)
        ]
        obstacles_dict = {f_num: obstacles for f_num in frame_numbers}

        return Frames.from_trajectories(trajectories, obstacles_dict)

    def load(self, print_progress: bool = True) -> Scenes:
        """For each entry (filepath, scene_name), creates a Scene instance."""
        if len(self.paths_and_names) == 0:
            return Scenes()
        scenes = {}
        for path, name in tqdm(
                self.paths_and_names,
                desc=f"Loading scenes for {self.dataset_name} dataset...",
                disable=not print_progress):
            scene_metadata = self.metadata[name]

            boundaries = JulichDatasetLoader.parse_polygon_string(scene_metadata["boundaries"])
            goals = JulichDatasetLoader.parse_goals_string(scene_metadata["goals"], self.rotate)
            scale_conversion = float(scene_metadata["scale_conversion"])
            bounding_box = JulichDatasetLoader.parse_bounding_box(scene_metadata["bounding_box"], self.rotate)
            frame_step = int(scene_metadata["frame_step"])
            fps = float(scene_metadata["fps"])

            scene = Scene(
                id=f"{self.dataset_name}_{name}",
                frames=JulichDatasetLoader._load_frames(path, boundaries, goals, scale_conversion, self.rotate, frame_step),
                bounding_box=bounding_box,
                frame_step=frame_step,
                fps=fps
            )
            scenes[scene.id] = scene
        return Scenes(scenes)