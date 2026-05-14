import shapely
import numpy as np
import pandas as pd

from entities.frame import Frames, Frame
from entities.obstacle import LineObstacle
from entities.vector2d import Point2D

class MeasurementArea:
    """
    Flexible class representing a measurement area, tracks variables within the area, and can be segmented for finer
    detail.

    A measurement area is defined by its bounding rectangle. It dissects the bounding rectangle into square-shaped
    segments based on the minimum segment size defined by the user, with respect to obstacles, and tracks relevant
    pedestrian info in each of its segments.

    Attributes:
        minx, miny, maxx, maxy: Bounding rectangle coordinates.
        min_size: Minimum segment size, if zero, then one segment (the bounding rectangle) is created.
        obstacles: Optional list of LineObstacle instances.
        flow_direction: Optional direction of flow.
    """
    def __init__(
        self,
        measurement_rect: tuple[Point2D, Point2D],
        min_size: float = 0.0,
        obstacles: list[LineObstacle] = None,
        flow_direction: Point2D = None
    ):
        (self.minx, self.miny), (self.maxx, self.maxy) = measurement_rect[0].to_tuple(), measurement_rect[1].to_tuple()
        if (self.minx > self.maxx) or (self.miny > self.maxy):
            raise AttributeError(f"The measurement area should be defined as (bottom_left, top_right).")
        if flow_direction is not None and flow_direction.magnitude() != 1.0:
            raise AttributeError(f"The flow direction vector should be a unit vector. Provided vector {flow_direction} \
                                 has magnitude {flow_direction.magnitude()}.")
        self.flow_direction = flow_direction
        if min_size == 0.0:
            min_size = max(abs(self.minx - self.maxx), abs(self.miny - self.maxy))
        self.min_size = min_size
        self.num_frames = 0
        self.df = pd.DataFrame()

        if obstacles is not None:
            self._create_segments(obstacles)

        # maps a measure to its relevant variables and allows for easier DataFrame manipulation
        self._mapping = {
            'velocity': {'vec': ['v_x', 'v_y'], 'mag': 'v_mag', 'agg': 'mean'},
            'acceleration': {'vec': ['a_x', 'a_y'], 'mag': 'a_mag', 'agg': 'mean'},
            'desired_force': {'vec': ['fd_x', 'fd_y'], 'mag': 'fd_mag', 'agg': 'mean'},
            'repulsive_agents': {'vec': ['fra_x', 'fra_y'], 'mag': 'fra_mag', 'agg': 'mean'},
            'repulsive_obs': {'vec': ['fro_x', 'fro_y'], 'mag': 'fro_mag', 'agg': 'mean'},
            'density': {'mag': 'count', 'agg': 'sum'},
            'orthogonal_velocity': {'mag': 'orthov_mag', 'agg': 'mean'}
        }

    def _create_segments(self, obstacles: list[LineObstacle] | shapely.MultiPolygon):
        """Segments the area into discrete square regions of size min_size."""
        if isinstance(obstacles, list):
            lines = [shapely.LineString([l.p1.to_tuple(), l.p2.to_tuple()]) for l in obstacles]
            polygons = list(shapely.polygonize(lines).geoms)
            obstacles = shapely.MultiPolygon(polygons)

        self.obstacles = obstacles
        minx, miny, maxx, maxy = self.minx, self.miny, self.maxx, self.maxy

        self.n_cols = np.ceil((maxx - minx) / self.min_size).astype(int)
        self.n_rows = np.ceil((maxy - miny) / self.min_size).astype(int)
        total_segments = self.n_rows * self.n_cols

        self.segments_shapes = []
        self.segment_areas = np.zeros(total_segments, dtype=np.float32)
        self.query_tree = np.zeros(total_segments, dtype=bool)

        square_area = self.min_size ** 2
        idx = 0
        for row in range(self.n_rows):
            for col in range(self.n_cols):
                x1, x2 = minx + (col * self.min_size), min(minx + (col + 1) * self.min_size, maxx)
                y1, y2 = miny + (row * self.min_size), min(miny + (row + 1) * self.min_size, maxy)
                square = shapely.Polygon([(x1, y1), (x2, y1), (x2, y2), (x1, y2), (x1, y1)])
                shape = shapely.difference(square, obstacles)

                self.segments_shapes.append(shape)
                self.segment_areas[idx] = shape.area
                if not shape.area == square_area and shape.area > 0:
                    self.query_tree[idx] = True

                idx += 1

    def get_bounds(self) -> tuple[float, float, float, float]:
        return self.minx, self.miny, self.maxx, self.maxy

    def get_obstacles(self) -> shapely.MultiPolygon:
        return self.obstacles

    def compute_measures(self, frames: Frames | Frame):
        """
        Computes all tracked measures defined in self._mapping, stores into internal Pandas DataFrame. 
        Define a single frame or a slice of frames for which the measures should be computed.
        """
        if not hasattr(self, 'obstacles'):
            if isinstance(frames, Frame):
                obstacles = frames.obstacles
                frames = {0: frames}
            else:
                obstacles = next(iter(frames.values())).obstacles
            self._create_segments(obstacles)

        self.num_frames = len(frames)

        records = []
        for frame_num, frame in enumerate(frames.values()):
            for person in frame.persons.values():
                col = int((person.position.x - self.minx) / self.min_size)
                row = int((person.position.y - self.miny) / self.min_size)

                if 0 <= col < self.n_cols and 0 <= row < self.n_rows:
                    idx = row * self.n_cols + col

                    if (self.query_tree[idx] and
                        not self.segments_shapes[idx].intersects(shapely.Point(person.position.x, person.position.y))):
                        continue

                    v_x, v_y, v_mag = np.nan, np.nan, np.nan
                    orthov_mag = np.nan
                    if person.velocity is not None:
                        (v_x, v_y), v_mag = person.velocity.to_tuple(), person.velocity.magnitude()
                        if self.flow_direction is not None:
                            orthov_mag = abs(person.velocity.dot(self.flow_direction))

                    a_x, a_y, a_mag = np.nan, np.nan, np.nan
                    if person.acceleration is not None:
                        (a_x, a_y), a_mag = person.acceleration.to_tuple(), person.acceleration.magnitude()

                    fd_x, fd_y, fd_mag = np.nan, np.nan, np.nan
                    fra_x, fra_y, fra_mag = np.nan, np.nan, np.nan
                    fro_x, fro_y, fro_mag = np.nan, np.nan, np.nan
                    if person.forces is not None:
                        (fd_x, fd_y), fd_mag = person.forces.desired.to_tuple(), person.forces.desired.magnitude()
                        (fra_x, fra_y), fra_mag = person.forces.repulsive_agents.to_tuple(), person.forces.repulsive_agents.magnitude()
                        (fro_x, fro_y), fro_mag = person.forces.repulsive_obs.to_tuple(), person.forces.repulsive_obs.magnitude()

                    records.append({
                        'frame_num': frame_num,
                        'seg_idx': idx,
                        'count': 1,
                        'v_x': v_x, 'v_y': v_y, 'v_mag': v_mag,
                        'a_x': a_x, 'a_y': a_y, 'a_mag': a_mag,
                        'orthov_mag': orthov_mag,
                        'fd_x': fd_x, 'fd_y': fd_y, 'fd_mag': fd_mag,
                        'fra_x': fra_x, 'fra_y': fra_y, 'fra_mag': fra_mag,
                        'fro_x': fro_x, 'fro_y': fro_y, 'fro_mag': fro_mag,
                    })
        self.df = pd.DataFrame(records)

    def get_measurement_profile(self, measure: str, magnitude: bool = False, frame_num: int | slice | None = None) -> np.ndarray:
        """
        Returns the segmented profile (2D array) of a chosen measure.

        Args:
            measure: The measure to compute the profile for.
            magnitude: Whether to compute the profile magnitude (if the measure is a vector).
            frame_num: Optional frame number or slice of frames to compute the profile for.
        """
        if measure not in self._mapping:
            raise ValueError(f'Measurement {measure} not supported, choose from {self._mapping.keys()}')

        total_segments = self.n_rows * self.n_cols
        config = self._mapping[measure]
        is_vector = ('vec' in config) and not magnitude

        if frame_num is None:
            df_filtered = self.df
            n_frames = self.num_frames
        elif isinstance(frame_num, slice):
            frames_range = range(*frame_num.indices(self.num_frames))
            df_filtered = self.df[self.df['frame_num'].isin(frames_range)]
            n_frames = max(1, len(frames_range))
        else:
            df_filtered = self.df[self.df['frame_num'] == frame_num]
            n_frames = 1

        if is_vector:
            flat_data = np.full((total_segments, 2), np.nan, dtype=np.float32)
            out_shape = (self.n_rows, self.n_cols, 2)
            cols = config['vec']
        else:
            flat_data = np.full(total_segments, np.nan, dtype=np.float32)
            out_shape = (self.n_rows, self.n_cols)
            cols = config['mag']

        min_valid_area = (self.min_size ** 2) * 0.05
        valid_cells = np.where(self.segment_areas > min_valid_area)[0]
        if not is_vector:
            flat_data[valid_cells] = 0.0
        if df_filtered.empty:
            return flat_data.reshape(out_shape)

        grouped = df_filtered.groupby('seg_idx')[cols].agg(config['agg'])
        if measure == 'density':
            idx = grouped.index
            flat_data[idx] = np.where(
                self.segment_areas[idx] > 0,
                grouped.values / (self.segment_areas[idx] * n_frames),
                0.0
            )
        elif is_vector:
            flat_data[grouped.index, 0] = grouped[config['vec'][0]].values
            flat_data[grouped.index, 1] = grouped[config['vec'][1]].values
        else:
            flat_data[grouped.index] = grouped.values

        return flat_data.reshape(out_shape)

    def get_measurement(self, measure: str) -> np.ndarray:
        """Retrieves a measure computed for the whole measurement area."""
        if measure not in self._mapping:
            raise ValueError(f'Measurement {measure} not supported, choose from {self._mapping.keys()}')

        if measure == 'density':
            values = np.zeros(self.num_frames, dtype=np.float32)
        else:
            values = np.full(self.num_frames, np.nan, dtype=np.float32)

        if self.df.empty:
            return values

        config = self._mapping[measure]

        grouped_by_frame = self.df.groupby('frame_num')[config['mag']].agg(config['agg'])
        if measure == 'density':
            total_area =  sum(self.segment_areas)
            if total_area > 0: values[grouped_by_frame.index] = grouped_by_frame.values / total_area
        else:
            values[grouped_by_frame.index] = grouped_by_frame.values

        return values

    @staticmethod
    def is_static(frames: Frames) -> bool:
        """Determines whether the obstacles in the measurement area are static."""
        obstacles = next(iter(frames.values())).obstacles
        for frame in frames.values():
            if obstacles != frame.obstacles:
                return False
        return True
