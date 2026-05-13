import numpy as np
from entities.frame import Frames
from entities.vector2d import Point2D

class MeasurementLine:
    """
    A cross-section tracking the times at which pedestrians cross it. Used for the cumulative plot and time gap
    calculations.
    """
    def __init__(self, measurement_line: tuple[Point2D, Point2D]):
        self.p1 = measurement_line[0]
        self.p2 = measurement_line[1]
        self.filtered_crossings = []
        self.cumulative_crossings = None

    def _relation(self, point: Point2D) -> float:
        """Computes to which side a point lies relative to the measurement line."""
        return np.sign((point.x - self.p1.x) * (self.p2.y - self.p1.y) - (point.y - self.p1.y) * (self.p2.x - self.p1.x))

    def compute_crossings(self, frames: Frames, mode: str = 'all'):
        """
        Computes the cumulative number of line crossings at each frame.

         Offers three modes:
            'all': Computes all pedestrian crossings.
            'first': Counts only the first time a pedestrian crosses the measurement line.
            'last': Counts only the last time a pedestrian crosses the measurement line.
        """
        if mode not in ['all', 'first', 'last']:
            raise ValueError('Invalid mode selected')

        crossings = []
        last_known_side = {}

        for frame in frames.values():
            pids = []
            for pid, person in frame.persons.items():
                side = self._relation(person.position)
                # if pid was on previous frame and on the opposite side, add to all crossings
                if pid in last_known_side and last_known_side[pid] * side < 0:
                    pids.append(pid)
                last_known_side[pid] = side
            crossings.append(pids)

        seen_pids = set()
        for pids in reversed(crossings) if mode == 'last' else crossings:
            if mode == 'all':
                self.filtered_crossings.append(pids)
            else:
                first_pids = [pid for pid in pids if pid not in seen_pids]
                seen_pids.update(first_pids)
                self.filtered_crossings.append(first_pids)

        if mode == 'last':
            self.filtered_crossings = list(reversed(self.filtered_crossings))
        total_crossings = 0
        self.cumulative_crossings = np.zeros(len(self.filtered_crossings), dtype=int)
        for i, pids in enumerate(self.filtered_crossings):
            total_crossings += len(pids)
            self.cumulative_crossings[i] = total_crossings

    def get_cumulative_crossings(self) -> np.ndarray:
        return self.cumulative_crossings

    def get_time_gaps(self, fps: float) -> np.ndarray:
        """Compute time gaps between pedestrians from the cumulative crossings."""
        last_count = 0
        last_frame = None
        delta_ts = []
        for frame_num, count in enumerate(self.cumulative_crossings):
            if last_count < count:
                if last_frame is not None: # skip first delta_t
                    delta_frame = frame_num - last_frame
                    delta_ts.append(delta_frame/fps)

                for i in range(count - (last_count + 1)): # if more pedestrians passed at the same time
                    delta_ts.append(0)

                last_frame = frame_num
                last_count = count
        return np.array(delta_ts, dtype=np.float32)

    def get_flow(self, fps: float) -> np.ndarray:
        """Compute the flow at the measurement line from the filtered crossings."""
        n_per_second = np.zeros(int(np.ceil(len(self.filtered_crossings) / fps)))

        for frame_num, pids in enumerate(self.filtered_crossings):
            count = len(pids)
            second = int(frame_num // fps)
            n_per_second[second] += count

        return n_per_second

