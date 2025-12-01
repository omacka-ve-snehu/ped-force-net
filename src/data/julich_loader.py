from data.base_loader import BaseLoader
from entities.vector2d import Point2D
from collections import defaultdict, OrderedDict
from entities.scene import Scene, Scenes
from entities.person import Person
from entities.obstacle import LineObstacle
from entities.frame import Frames, Trajectories, Trajectory
from tqdm import tqdm
import os

class JulichLoader(BaseLoader):
    def _load_frames(
        self,
        path: str,
        boundaries: str,
        goal: Point2D
    ) -> Frames:
        parsed_file = JulichLoader.parse_file(path)
        
        trajectories_raw = defaultdict(lambda: OrderedDict())
        for person_id, frame_number, x, y in parsed_file:
            trajectories_raw[person_id][frame_number] = Person(
                id=person_id,
                position=Point2D(x=x*0.01, y=y*0.01),  # conversion from cm to meters
                goal=goal
            )
        trajectories = Trajectories({k: Trajectory(person_id=k, records=v) for k, v in trajectories_raw.items()})
        frame_numbers = list(sorted(set([f_num for t in trajectories.values() for f_num in t.records.keys()])))

        obstacles = [
            LineObstacle(p1=obstacle[i], p2=obstacle[i + 1]) 
            for obstacle in JulichLoader.parse_polygon_string(boundaries)
            for i in range(len(obstacle) - 1)
        ]
        obstacles_dict = {f_num: obstacles for f_num in frame_numbers}

        return Frames.from_trajectories(trajectories, obstacles_dict)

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
    def parse_polygon_string(polygon_str: str) -> list[list[Point2D]]:
        def parse_coordinates(coord_str: str) -> list[Point2D]:
            coord_pairs = coord_str.strip("()").split(", ")
            points = [Point2D(float(y), float(x)) for x, y in (pair.split() for pair in coord_pairs)]
            return points
        ring_strs = polygon_str.replace("POLYGON ((", "").replace("))", "").split("), (")
        rings = [parse_coordinates(ring) for ring in ring_strs]
        return rings

class JulichCaserneLoader(JulichLoader):
    fps = 25.0
    frame_step = 1
    default_path = "./data/datasets/julich_bottleneck_caserne"

    default_scenes = [
        'b090', 'b100', 'b110', 'b120', 'b140', 
        'b180', 'b200', 'b220', 'b250', 'l0', 
        'l2', 'l4', 'b160'
    ]

    goal_position = Point2D(x=4.9, y=0.0)
    
    bounding_box = (Point2D(x=-4.0, y=-4.0), Point2D(x=5.0, y=4.0))

    boundaries = {
        "synth1": "POLYGON ((-3.5 -3.5, -3.5 0, -0.8 0, -0.8 4, -0.85 4, -0.85 0.05, -3.55 0.05, -3.55 -3.5), (3.5 -3.5, 3.5 0, 0.8 0, 0.8 4, 0.85 4, 0.85 0.05, 3.55 0.05, 3.55 -3.5))",
        "b090": "POLYGON ((-3.5 -3.5, -3.5 0, -0.45 0, -0.45 4, -0.5 4, -0.5 0.05, -3.55 0.05, -3.55 -3.5), (3.5 -3.5, 3.5 0, 0.45 0, 0.45 4, 0.5 4, 0.5 0.05, 3.55 0.05, 3.55 -3.5))",
        "b100": "POLYGON ((-3.5 -3.5, -3.5 0, -0.5 0, -0.5 4, -0.55 4, -0.55 0.05, -3.55 0.05, -3.55 -3.5), (3.5 -3.5, 3.5 0, 0.5 0, 0.5 4, 0.55 4, 0.55 0.05, 3.55 0.05, 3.55 -3.5))",
        "b110": "POLYGON ((-3.5 -3.5, -3.5 0, -0.55 0, -0.55 4, -0.6 4, -0.6 0.05, -3.55 0.05, -3.55 -3.5), (3.5 -3.5, 3.5 0, 0.55 0, 0.55 4, 0.6 4, 0.6 0.05, 3.55 0.05, 3.55 -3.5))",
        "b120": "POLYGON ((-3.5 -3.5, -3.5 0, -0.6 0, -0.6 4, -0.65 4, -0.65 0.05, -3.55 0.05, -3.55 -3.5), (3.5 -3.5, 3.5 0, 0.6 0, 0.6 4, 0.65 4, 0.65 0.05, 3.55 0.05, 3.55 -3.5))",
        "b140": "POLYGON ((-3.5 -3.5, -3.5 0, -0.7 0, -0.7 4, -0.75 4, -0.75 0.05, -3.55 0.05, -3.55 -3.5), (3.5 -3.5, 3.5 0, 0.7 0, 0.7 4, 0.75 4, 0.75 0.05, 3.55 0.05, 3.55 -3.5))",
        "b160": "POLYGON ((-3.5 -3.5, -3.5 0, -0.8 0, -0.8 4, -0.85 4, -0.85 0.05, -3.55 0.05, -3.55 -3.5), (3.5 -3.5, 3.5 0, 0.8 0, 0.8 4, 0.85 4, 0.85 0.05, 3.55 0.05, 3.55 -3.5))",
        "b180": "POLYGON ((-3.5 -3.5, -3.5 0, -0.9 0, -0.9 4, -0.95 4, -0.95 0.05, -3.55 0.05, -3.55 -3.5), (3.5 -3.5, 3.5 0, 0.9 0, 0.9 4, 0.95 4, 0.95 0.05, 3.55 0.05, 3.55 -3.5))",
        "b200": "POLYGON ((-3.5 -3.5, -3.5 0, -1 0, -1 4, -1.05 4, -1.05 0.05, -3.55 0.05, -3.55 -3.5), (3.5 -3.5, 3.5 0, 1 0, 1 4, 1.05 4, 1.05 0.05, 3.55 0.05, 3.55 -3.5))",
        "b220": "POLYGON ((-3.5 -3.5, -3.5 0, -1.1 0, -1.1 4, -1.15 4, -1.15 0.05, -3.55 0.05, -3.55 -3.5), (3.5 -3.5, 3.5 0, 1.1 0, 1.1 4, 1.15 4, 1.15 0.05, 3.55 0.05, 3.55 -3.5))",
        "b250": "POLYGON ((-3.5 -3.5, -3.5 0, -1.25 0, -1.25 4, -1.3 4, -1.3 0.05, -3.55 0.05, -3.55 -3.5), (3.5 -3.5, 3.5 0, 1.25 0, 1.25 4, 1.3 4, 1.3 0.05, 3.55 0.05, 3.55 -3.5))",
        "l0": "POLYGON ((-3.5 -3.5, -3.5 0, -0.6 0, -0.6 0.06, -1.3 0.06, -1.3 4, -1.35 4, -1.35 4, -1.35 0.06, -3.55 0.06, -3.55 -3.5), (3.5 -3.5, 3.5 0, 0.6 0, 0.6 0.06, 1.3 0.06, 1.3 4, 1.35 4, 1.35 4, 1.35 0.06, 3.55 0.06, 3.55 -3.5))",
        "l2": "POLYGON ((-3.5 -3.5, -3.5 0, -0.6 0, -0.6 2.1, -1.3 4, -1.35 4, -0.65 2.1, -0.65 0.05, -3.55 0.05, -3.55 -3.5), (3.5 -3.5, 3.5 0, 0.6 0, 0.6 2.1, 1.3 4, 1.35 4, 0.65 2.1, 0.65 0.05, 3.55 0.05, 3.55 -3.5))",
        "l4": "POLYGON ((-3.5 -3.5, -3.5 0, -0.6 0, -0.6 4, -0.65 4, -0.65 0.05, -3.55 0.05, -3.55 -3.5), (3.5 -3.5, 3.5 0, 0.6 0, 0.6 4, 0.65 4, 0.65 0.05, 3.55 0.05, 3.55 -3.5))"
    }

    def __init__(self, paths_and_names: list[tuple[str, str]] = None):
        if paths_and_names is not None:
            self.paths_and_names = paths_and_names
        else:
            self.paths_and_names = [(os.path.join(self.default_path, (name + '.txt')), name) for name in self.default_scenes]
        
    
    def load(self, print_progress: bool = True) -> Scenes:
        scenes = {}
        for path, name in tqdm(
            self.paths_and_names, 
            desc=f"Loading scenes for juelich_hermes dataset...", 
            disable=not print_progress):
            scene = Scene(
                id=f"juelich_{name}",
                frames=self._load_frames(path, self.boundaries[name], self.goal_position),
                bounding_box=self.bounding_box,
                frame_step=self.frame_step,
                fps=self.fps
            )
            scenes[scene.id] = scene
        return Scenes(scenes)

class JulichHermesLoader(JulichLoader):
    fps = 16.0
    frame_step = 1
    default_path = "./data/datasets/julich_hermes"

    default_scenes = [
        "ao-240-400", "ao-300-400", "ao-440-400", "ao-500-400",
        "eo-240-050-240", "eo-240-060-240",  "eo-240-080-240", "eo-240-100-240", 
        "eo-240-150-240", "eo-240-240-240", "eo-300-050-300", "eo-300-060-300", 
        "eo-300-080-300", "eo-300-150-300", "eo-300-300-300", "eo-300-frei1",
        "uo-050-180-180", "uo-065-240-240", "uo-080-300-300", "uo-100-180-180", 
        "uo-120-300-300", "uo-145-180-180", "uo-180-180-070", "uo-180-180-120", 
        "uo-180-180-180", "uo-180-300-300",  "uo-240-240-100", "uo-240-240-160",
        "uo-240-240-240", "uo-300-300-080", "uo-300-300-120", "uo-300-300-200", 
        "uo-300-300-300",
        "ao-360-400", "eo-300-100-300", "uo-240-300-300"
    ]

    goal_positions = {
        "eo": Point2D(x=4.9, y=-1.25),  #ecke offen, flow in a corner
        "ao": Point2D(x=6.0, y=0.9),   #ausgang offen, flow through a bottleneck
        "uo180": Point2D(x=7.0, y=0.9),   #unidirektional offen, flow in a corridor
        "uo240": Point2D(x=7.0, y=1.2),
        "uo300": Point2D(x=7.0, y=1.5),
    }
    
    bounding_boxes = {
        "eo": (Point2D(x=-6.0, y=-6.0), Point2D(x=6.0, y=6.0)),
        "ao": (Point2D(x=-6.0, y=-4.0), Point2D(x=6.0, y=6.0)),
        "uo": (Point2D(x=-9.0, y=-4.0), Point2D(x=7.0, y=6.0)),    
    }

    boundaries = {
        "eo-300-300-300": "POLYGON ((4 0, 0 0, 0 4, 1 4, 1 1, 4 1, 4 0), (-3 -3, 4 -3, 4 -4, -4 -4, -4 4, -3 4, -3 -3))",
        "eo-300-100-300": "POLYGON ((4 0, 0 0, 0 4, 1 4, 1 1, 4 1, 4 0), (-3 -3, 4 -3, 4 -4, -4 -4, -4 4, -3 4, -3 -3))",
        "eo-240-050-240": "POLYGON ((4 0, 0 0, 0 4, 1 4, 1 1, 4 1, 4 0), (-2.45 -2.4, 4 -2.4, 4 -3.4, -3.45 -3.4, -3.45 4, -2.45 4, -2.45 -2.4))",
        "eo-240-060-240": "POLYGON ((4 0, 0 0, 0 4, 1 4, 1 1, 4 1, 4 0), (-2.45 -2.4, 4 -2.4, 4 -3.4, -3.45 -3.4, -3.45 4, -2.45 4, -2.45 -2.4))",
        "eo-240-080-240": "POLYGON ((4 0, 0 0, 0 4, 1 4, 1 1, 4 1, 4 0), (-2.45 -2.4, 4 -2.4, 4 -3.4, -3.45 -3.4, -3.45 4, -2.45 4, -2.45 -2.4))",
        "eo-240-100-240": "POLYGON ((4 0, 0 0, 0 4, 1 4, 1 1, 4 1, 4 0), (-2.45 -2.4, 4 -2.4, 4 -3.4, -3.45 -3.4, -3.45 4, -2.45 4, -2.45 -2.4))",
        "eo-240-150-240": "POLYGON ((4 0, 0 0, 0 4, 1 4, 1 1, 4 1, 4 0), (-2.45 -2.4, 4 -2.4, 4 -3.4, -3.45 -3.4, -3.45 4, -2.45 4, -2.45 -2.4))",
        "eo-240-240-240": "POLYGON ((4 0, 0 0, 0 4, 1 4, 1 1, 4 1, 4 0), (-2.45 -2.4, 4 -2.4, 4 -3.4, -3.45 -3.4, -3.45 4, -2.45 4, -2.45 -2.4))",
        "eo-300-050-300": "POLYGON ((4 0, 0 0, 0 4, 1 4, 1 1, 4 1, 4 0), (-3 -3, 4 -3, 4 -4, -4 -4, -4 4, -3 4, -3 -3))",
        "eo-300-060-300": "POLYGON ((4 0, 0 0, 0 4, 1 4, 1 1, 4 1, 4 0), (-3 -3, 4 -3, 4 -4, -4 -4, -4 4, -3 4, -3 -3)))",
        "eo-300-080-300": "POLYGON ((4 0, 0 0, 0 4, 1 4, 1 1, 4 1, 4 0), (-3 -3, 4 -3, 4 -4, -4 -4, -4 4, -3 4, -3 -3))",
        "eo-300-150-300": "POLYGON ((4 0, 0 0, 0 4, 1 4, 1 1, 4 1, 4 0), (-3 -3, 4 -3, 4 -4, -4 -4, -4 4, -3 4, -3 -3))",
        "eo-300-frei1": "POLYGON ((4 0, 0 0, 0 4, 1 4, 1 1, 4 1, 4 0), (-3 -3, 4 -3, 4 -4, -4 -4, -4 4, -3 4, -3 -3))",
        "ao-360-400": "POLYGON ((6 -0.5, 6 0.5, 2.7 0.5, 2.7 -0.5, 6 -0.5), (-0.9 0.5, -4 0.5, -4 -0.5, -0.9 -0.5, -0.9 0.5))",
        "ao-240-400": "POLYGON ((6 -0.5, 6 0.5, 2.05 0.5, 2.05 -0.5, 6 -0.5), (-0.35 0.5, -4 0.5, -4 -0.5, -0.35 -0.5, -0.35 0.5))",
        "ao-500-400": "POLYGON ((6 -0.5, 6 0.5, 3.4 0.5, 3.4 -0.5, 6 -0.5), (-1.5 0.5, -4 0.5, -4 -0.5, -1.5 -0.5, -1.5 0.5))",
        "ao-440-400": "POLYGON ((6 -0.5, 6 0.5, 3.1 0.5, 3.1 -0.5, 6 -0.5), (-1.3 0.5, -4 0.5, -4 -0.5, -1.3 -0.5, -1.3 0.5))",
        "ao-300-400": "POLYGON ((6 -0.5, 6 0.5, 2.35 0.5, 2.35 -0.5, 6 -0.5), (-0.55 0.5, -4 0.5, -4 -0.5, -0.55 -0.5, -0.55 0.5))",
        "uo-050-180-180": "POLYGON ((0 4, 0 -8, 0.65 -8, 0.65 -8.01, -0.01 -8.01, -0.01 4, 0 4), (1.15 -8, 1.8 -8, 1.8 4, 1.81 4, 1.81 -8.01, 1.15 -8.01, 1.15 -8)",
        "uo-065-240-240": "POLYGON ((0 4, 0 -8, 0.875 -8, 0.875 -8.01, -0.01 -8.01, -0.01 4, 0 4), (1.525 -8, 2.4 -8, 2.4 4, 2.41 4, 2.41 -8.01, 1.525 -8.01, 1.525 -8))",
        "uo-080-300-300": "POLYGON ((0 -8, 1.1 -8, 1.1 -8.01, -0.01 -8.01, -0.01 4, 0 4, 0 -8), (1.9 -8, 3 -8, 3 4, 3.01 4, 3.01 -8.01, 1.9 -8.01, 1.9 -8))",
        "uo-100-180-180": "POLYGON ((-0.85 -8, 0.15 -8, 0.15 -8.01, -0.86 -8.01, -0.86 -3.99, -0.01 -3.99, -0.01 4, 0 4, 0 -4, -0.85 -4, -0.85 -8), (0.65 -8, 1.15 -8, 1.15 -8.01, 0.65 -8.01, 0.65 -8), (1.65 -8, 2.65 -8, 2.65 -4, 1.8 -4, 1.8 4, 1.81 4, 1.81 -3.99, 2.66 -3.99, 2.66 -8.01, 1.65 -8.01, 1.65 -8))",       
        "uo-120-300-300": "POLYGON ((0 -8, 0.6 -8, 0.6 -8.01, -0.01 -8.01, -0.01 4, 0 4, 0 -8), (1.2 -8, 1.8 -8, 1.8 -8.01, 1.2 -8.01, 1.2 -8), (2.4 -8, 3 -8, 3 4, 3.01 4, 3.01 -8.01, 2.4 -8.01, 2.4 -8))",        
        "uo-145-180-180": "POLYGON ((-0.18 -8, -0.9 -8, -0.9 -4, 0 -4, 0 4, -0.01 4, -0.01 -3.99, -0.91 -3.99, -0.91 -8.01, -0.18 -8.01, -0.18 -8), (0.54 -8, 1.26 -8, 1.26 -8.01, 0.54 -8.01, 0.54 -8), (1.98 -8, 2.7 -8, 2.7 -4, 1.8 -4, 1.8 4, 1.81 4, 1.81 -3.99, 2.71 -3.99, 2.71 -8.01, 1.98 -8.01, 1.98 -8))",        
        "uo-180-180-070": "POLYGON ((0 -8, -1 -8, -1 -4, 0 -4, 0 4, 0.55 4, 0.55 4.01, -0.01 4.01, -0.01 -3.99, -1.01 -3.99, -1.01 -8.01, 0 -8.01, 0 -8), (1.8 -8, 2.8 -8, 2.8 -4, 1.8 -4, 1.8 4, 1.25 4, 1.25 4.01, 1.81 4.01, 1.81 -3.99, 2.81 -3.99, 2.81 -8.01, 1.8 -8.01, 1.8 -8))",
        "uo-180-180-120": "POLYGON ((0 -8, -1 -8, -1 -4, 0 -4, 0 4, 0.3 4, 0.3 4.01, -0.01 4.01, -0.01 -3.99, -1.01 -3.99, -1.01 -8.01, 0 -8.01, 0 -8), (1.8 -8, 2.8 -8, 2.8 -4, 1.8 -4, 1.8 4, 1.5 4, 1.5 4.01, 1.81 4.01, 1.81 -3.99, 2.81 -3.99, 2.81 -8.01, 1.8 -8.01, 1.8 -8))",
        "uo-180-180-180": "POLYGON ((-1 -8, 0.8 -8, 0.8 -8.01, -1.01 -8.01, -1.01 -3.99, -0.01 -3.99, -0.01 4, 0 4, 0 -4, -1 -4, -1 -8), (2.6 -8, 3.5 -8, 3.5 -4, 1.8 -4, 1.8 4, 1.81 4, 1.81 -3.99, 3.56 -3.99, 3.56 -8.01, 2.6 -8.01, 2.6 -8))",
        "uo-180-300-300": "POLYGON ((-0.9 -8, 0 -8, 0 -8.01, -0.91 -8.01, -0.91 -3.99, -0.01 -3.99, -0.01 4, 0 4, 0 -4, -0.9 -4, -0.9 -8), (0.9 -8, 1.8 -8, 1.8 -8.01, 0.9 -8.01, 0.9 -8), (2.7 -8, 3.6 -8, 3.6 -4, 3 -4, 3 4, 3.01 4, 3.01 -3.99, 3.61 -3.99, 3.61 -8.01, 2.7 -8.01, 2.7 -8))",
        "uo-240-240-100": "POLYGON ((0 -8, -1 -8, -1 -4, 0 -4, 0 4, 0.7 4, 0.7 4.01, -0.01 4.01, -0.01 -3.99, -1.01 -3.99, -1.01 -8.01, 0 -8.01, 0 -8), (2.4 -8, 3.4 -8, 3.4 -4, 2.4 -4, 2.4 4, 1.7 4, 1.7 4.01, 2.41 4.01, 2.41 -3.99, 3.41 -3.99, 3.41 -8.01, 2.4 -8.01, 2.4 -8))",
        "uo-240-240-160": "POLYGON ((0 -8, -1 -8, -1 -4, 0 -4, 0 4, 0.4 4, 0.4 4.01, -0.01 4.01, -0.01 -3.99, -1.01 -3.99, -1.01 -8.01, 0 -8.01, 0 -8), (2.4 -8, 3.4 -8, 3.4 -4, 2.4 -4, 2.4 4, 2 4, 2 4.01, 2.41 4.01, 2.41 -3.99, 3.41 -3.99, 3.41 -8.01, 2.4 -8.01, 2.4 -8))",
        "uo-240-240-240": "POLYGON ((0 -8, -1 -8, -1 -4, 0 -4, 0 4, -0.01 4, -0.01 -3.99, -1.01 3.99, -1.01 -8.01, 0 -8.01, 0 -8), (2.4 -8, 3.4 -8, 3.4 -4, 2.4 -4, 2.4 4, 2.41 4, 2.41 -3.99, 3.41 -3.99, 3.41 -8.01, 2.4 -8.01, 2.4 -8))",
        "uo-240-300-300": "POLYGON ((-0.7 -8, 0.3 -8, 0.3 -8.01, -0.71 -8.01, -0.71 -3.99, -0.01 -3.99, -0.01 4, 0 4, 0 -4, -0.7 -4, -0.7 -8), (2.7 -8, 3.7 -8, 3.7 -4, 3 -4, 3 4, 3.01 4, 3.01 -3.99, 3.71 -3.99, 3.71 -8.01, 2.7 -8.01, 2.7 -8))",        
        "uo-300-300-080": "POLYGON ((3 -8, 4 -8, 4 -4, 3 -4, 3 4, 1.9 4, 1.9 4.01, 3.01 4.01, 3.01 -3.99, 4.01 -3.99, 4.01 -8.01, 3 -8.01, 3 -8), (0 -4, 0 4, 1.1 4, 1.1 4.01, -0.01 4.01, -0.01 -3.99, -1.01 -3.99, -1.01 -8.01, 0 -8.01, 0 -8, -1 -8, -1 -4, 0 -4))",
        "uo-300-300-300": "POLYGON ((0 -8, -1 -8, -1 -4, 0 -4, 0 4, -0.01 4, -0.01 -3.99, -1.01 -3.99, -1.01 -8.01, 0 -8.01, 0 -8), (3 -8, 4 -8, 4 -4, 3 -4, 3 4, 3.01 4, 3.01 -3.99, 4.01 -3.99, 4.01 -8.01, 3 -8.01, 3 -8))",
        "uo-300-300-200": "POLYGON ((0 -8, -1 -8, -1 -4, 0 -4, 0 4, 0.5 4, 0.5 4.01, -0.01 4.01, -0.01 -3.99, -1.01 -3.99, -1.01 -8.01, 0 -8.01, 0 -8), (3 -8, 4 -8, 4 -4, 3 -4, 3 4, 2.5 4, 2.5 4.01, 3.01 4.01, 3.01 -3.99, 4.01 -3.99, 4.01 -8.01, 3 -8.01, 3 -8))",
        "uo-300-300-120": "POLYGON ((0 -8, -1 -8, -1 -4, 0 -4, 0 4, 0.9 4, 0.9 4.01, -0.01 4.01, -0.01 -3.99, -1.01 -3.99, -1.01 -8.01, 0 -8.01, 0 -8), (3 -8, 4 -8, 4 -4, 3 -4, 3 4, 2.1 4, 2.1 4.01, 3.01 4.01, 3.01 -3.99, 4.01 -3.99, 4.01 -8.01, 3 -8.01, 3 -8))",
    }

    def __init__(self, paths_and_names: list[tuple[str, str]] = None):
        if paths_and_names is not None:
            self.paths_and_names = paths_and_names
        else:
            self.paths_and_names = [(os.path.join(self.default_path, (name + '.txt')), name) for name in self.default_scenes]
        
    
    def load(self, print_progress: bool = True) -> Scenes:
        scenes = {}
        for path, name in tqdm(
            self.paths_and_names, 
            desc=f"Loading scenes for juelich_hermes dataset...", 
            disable=not print_progress):
            scene_bounding_box = scene_name.split('-')[0]
            scene_goal = scene_bounding_box
            if scene_goal == "uo":
                scene_goal += scene_name.split('-')[2]

            goal_position = goal_positions[scene_goal]
            scene = Scene(
                id=f"juelich_{name}",
                frames = self._load_frames(path, self.boundaries[name], goal_positions),
                bounding_box=self.bounding_boxes[scene_bounding_box],
                fps=self.fps
            )
            scenes[scene.id] = scene
        return Scenes(scenes)
