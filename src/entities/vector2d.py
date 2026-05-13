import math
from dataclasses import dataclass, field
from typing import Optional, Union, TypeVar, Any, Callable
import torch
import numpy as np

T = TypeVar('T', bound='Point2D')

@dataclass(frozen=True)
class Point2D:
    """
    Class representing a point/vector in 2D space, where np_array is the underlying container. Provides methods for
    arithmetic operations with vectors/scalars (e.g., addition, subtraction, etc.)

    Attributes:
        np_array: The underlying container.
    """
    np_array: np.array = field(init=False)

    def __init__(self, x: Optional[Any] = None, y: Optional[float] = None, np_array: Optional[np.ndarray] = None):
        """
        A Point2D can be initialized by either a numpy array, provided positionally or by keyword or values x and y explicitly.
        """
        if np_array is not None:
            # NumPy array passed by keyword, e.g., Point2D(np_array = np.array(5.0, 10.0))
            if x is not None or y is not None:
                 raise ValueError("Cannot provide both x/y coordinates and np_array.")
            coords = np_array
        elif isinstance(x, np.ndarray):
            # NumPy array passed positionally, e.g., Point2D(np.array(5.0, 10.0))
            if y is not None:
                 raise ValueError("If a NumPy array is passed positionally, 'y' must not be set.")
            coords = x
        elif x is not None and y is not None:
            # Both x and y are given, e.g., Point2D(5.0, 10.0)
            coords = np.array([x, y], dtype=np.float32)
        elif x is None and y is None:
            # No arguments, e.g., Point2D()
            coords = np.array([0.0, 0.0], dtype=np.float32)
        else:
            # Only one coordinate is missing, e.g., Point2D(x=5.0)
            raise ValueError("Must provide both x and y coordinates, or just np_array.")

        object.__setattr__(self, 'np_array', coords)
    
    @property
    def x(self) -> float:
        return float(self.np_array[0])

    @property
    def y(self) -> float:
        return float(self.np_array[1])

    def to_tuple(self) -> tuple[float, float]:
        return (float(self.np_array[0]), float(self.np_array[1]))

    def to_list(self) -> list[float]:
        return self.np_array.tolist()

    def to_int_tuple(self) -> tuple[int, int]:
        return (int(self.np_array[0]), int(self.np_array[1]))

    def __repr__(self):
        return f"{self.__class__.__name__}({self.np_array[0]}, {self.np_array[1]})"

    def __add__(self, other: Union[int, float, "Point2D"]) -> "Point2D":
        if isinstance(other, Point2D):
            return self.__class__(self.np_array + other.np_array)
        elif isinstance(other, (int, float)):
            return self.__class__(self.np_array + other)
        else:
            raise TypeError(f"Unsupported type for addition: {type(other)}")

    def __sub__(self, other: Union[int, float, "Point2D"]) -> "Point2D":
        return self + (-other) 

    def __mul__(self, scalar: Union[int, float]) -> "Point2D":
        return self.__class__(self.np_array * scalar)

    def __rmul__(self, scalar: Union[int, float]) -> "Point2D":
        return self.__mul__(scalar)

    def __truediv__(self, scalar: Union[int, float]) -> "Point2D":
        return self.__class__(self.np_array / scalar)

    def __neg__(self) -> "Point2D":
        return self.__class__(-self.np_array)

    def magnitude(self) -> float:
        return np.linalg.norm(self.np_array)        

    def normalize(self) -> "Point2D":
        mag = self.magnitude()
        if mag == 0:
            return self.__class__(0, 0)
        return self.__class__(self.np_array / mag)

    def dot(self, other: "Point2D") -> float:
        return float(np.dot(self.np_array, other.np_array))     

    def direction_to(self, other: "Point2D") -> "Point2D":
        return (other - self).normalize()

    def angle(self) -> float:
        return float(np.arctan2(self.np_array[1], self.np_array[0]))

    def rotate(self, angle: float) -> "Point2D":
        return self.__class__(self.x * np.cos(angle) - self.y * np.sin(angle), self.x * np.sin(angle) + self.y * np.cos(angle))

    def clamp(self, max_magnitude: float) -> "Point2D":
        mag = self.magnitude()
        if mag > max_magnitude:
            return self.normalize() * max_magnitude
        return self

    @staticmethod
    def zero() -> "Point2D":
        return Point2D(0.0, 0.0)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Point2D):
            return False
        return bool(np.all(np.isclose(self.np_array, other.np_array)))

    def __getitem__(self, index: int) -> float:
        return float(self.np_array[index])

    def __len__(self) -> int:
        return 2

    def to_tensor(self, device: torch.device | str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.from_numpy(self.np_array).to(device=device, dtype=dtype)

    def to_numpy(self, dtype: np.dtype = np.float32) -> np.ndarray:
        return self.np_array

    def to_json(self) -> dict:
        return {"x": self.x, "y": self.y}

    @staticmethod
    def calculate_average_change(points: list[T], delta_time: float, result_type: type[T]) -> T:
        """Calculate the average change in x and y for a sequence of points over a specified delta_time."""
        if len(points) < 2:
            raise ValueError("Need at least two points.")

        dx_total, dy_total = 0.0, 0.0
        for i in range(1, len(points)):
            dx_total += (points[i].x - points[i - 1].x) / delta_time
            dy_total += (points[i].y - points[i - 1].y) / delta_time

        avg_dx = dx_total / (len(points) - 1)
        avg_dy = dy_total / (len(points) - 1)
        return result_type(avg_dx, avg_dy)

    def is_within(self, bottom_left: "Point2D", top_right: "Point2D") -> bool:
        """
        Determines whether a point is within the bounding rectangle given by bottom-left and top-right coordinates.
        """
        return (
            np.all(np.logical_and(bottom_left.np_array <= self.np_array,
                        self.np_array <= top_right.np_array))
        )

    def save(self) -> dict:
        """Return a plain JSON-serializable dict representation."""
        return {"x": float(self.x), "y": float(self.y)}

    @staticmethod
    def load(data: dict) -> "Point2D":
        """Reconstruct Point2D from a JSON dict."""
        return Point2D(float(data["x"]), float(data["y"]))

@dataclass(frozen=True)
class Velocity(Point2D):
    """Dataclass representing velocity in a 2D space"""
    def __init__(self, x: Optional[Any] = None, y: Optional[float] = None, np_array: Optional[np.ndarray] = None):
        super().__init__(x=x, y=y, np_array=np_array)

    @staticmethod
    def from_points(positions: list[Point2D], delta_time: float) -> "Velocity":
        """Calculates the velocity from positions using the finite difference method."""
        return Point2D.calculate_average_change(positions, delta_time, Velocity)


@dataclass(frozen=True)
class Acceleration(Point2D):
    """Dataclass representing acceleration in a 2D space"""
    def __init__(self, x: Optional[Any] = None, y: Optional[float] = None, np_array: Optional[np.ndarray] = None):
        super().__init__(x=x, y=y, np_array=np_array)

    @staticmethod
    def from_velocities(velocities: list[Velocity], delta_time: float) -> "Acceleration":
        """Calculates the acceleration from velocities using the finite difference method."""
        return Point2D.calculate_average_change(velocities, delta_time, Acceleration)

def kinematic_equation(cur_positions: Any, cur_velocities: Any, cur_accelerations: Any, delta_times: Any) -> tuple[Any, Any]:
    """Applies the kinematic update rule to infer new positions and velocities given accelerations."""
    next_positions = (
        cur_positions
        + cur_velocities * delta_times
        + 0.5 * cur_accelerations * delta_times**2
    )
    next_velocities = (
        cur_velocities
        + cur_accelerations * delta_times
    )
    return next_positions, next_velocities

def closest_point_on_line(point: Point2D, line_start: Point2D, line_end: Point2D, eps: float = 1e-6) -> Point2D:
    """Helper function computing the orthogonal projection of a point onto a line."""
    line_vec = line_end - line_start
    point_vec = point - line_start
    line_len = line_vec.magnitude()
    line_unit_vec = line_vec * (1 / (line_len + eps))
    projection_length = point_vec.dot(line_unit_vec)

    # Clamp projection length to line segment bounds [0, line_len]
    projection_length = max(0, min(line_len, projection_length))
    closest_point = line_start + line_unit_vec * projection_length
    
    return closest_point

@dataclass(frozen=True)
class ForceDecomposition:
    """Decomposes total force into three components as in the SFM."""
    desired: Acceleration
    repulsive_obs: Acceleration
    repulsive_agents: Acceleration

    def total(self) -> Acceleration:
        """Return the vector sum of all components (if any are present)."""
        parts = [f for f in [self.desired, self.repulsive_obs, self.repulsive_agents]]
        total_x = sum(p.x for p in parts)
        total_y = sum(p.y for p in parts)
        return Acceleration(x=total_x, y=total_y)

    def save(self) -> dict:
        return {
            "desired": self.desired.save(),
            "repulsive_obs": self.repulsive_obs.save(),
            "repulsive_agents": self.repulsive_agents.save()
        }

    @staticmethod
    def load(data: dict) -> "ForceDecomposition":
        return ForceDecomposition(
            desired=Acceleration.load(data["desired"]),
            repulsive_obs=Acceleration.load(data["repulsive_obs"]),
            repulsive_agents=Acceleration.load(data["repulsive_agents"])
        )

@dataclass(frozen=True)
class Line2D:
    """Simple dataclass representing a 2D line."""
    p1: Point2D
    p2: Point2D

    def normalized(self, pos_scale: Callable[[Point2D], Point2D] = lambda x: x) -> "Line2D":
        return Line2D(
            p1=pos_scale(self.p1),
            p2=pos_scale(self.p2)
        )

    def dist(self, p: Point2D) -> float:
        """Calculates the distance between itself and a point."""
        if self.p1 == self.p2:
            return (p - self.p1).magnitude()
        closest_point = closest_point_on_line(p, self.p1, self.p2)

        return (p - closest_point).magnitude()

    def save(self) -> dict:
        return {
            "p1": self.p1.save(),
            "p2": self.p2.save(),
        }

    @staticmethod
    def load(data: dict) -> "Line2D":
        return Line2D(
            p1=Point2D.load(data["p1"]),
            p2=Point2D.load(data["p2"]),
        )