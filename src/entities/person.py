from dataclasses import dataclass, replace
from entities.vector2d import Point2D, Line2D, Velocity, Acceleration
from entities.vector2d import kinematic_equation, ForceDecomposition
from typing import Optional, Callable

@dataclass(frozen=True)
class Person:
    """
    Dataclass representing a person in a specific frame.

    Attributes:
        id: The unique id of the person.
        position: The position of the person in the frame.
        goal: The goal of the person.
        velocity: The velocity of the person in the frame.
        acceleration: The acceleration of the person in the frame.
        forces: Acceleration decomposed into desired, repulsive interaction and repulsive obstacle forces.
        interaction_mask: A boolean mask indicating whether the person sees other pedestrians in the frame.
        ray_points: A list of directions and distances of points on wall segments that the person sees.
    """

    id: int
    position: Point2D
    goal: Line2D
    velocity: Optional[Velocity] = None
    acceleration: Optional[Acceleration] = None
    forces: Optional[ForceDecomposition] = None
    interaction_mask: Optional[dict] = None
    ray_points: Optional[list] = None

    def replace(self, **kwargs) -> "Person":
        """Return a copy of this Person with specified fields replaced."""
        return replace(self, **kwargs)

    def normalized(
        self, 
        pos_scale: Callable[[Point2D], Point2D] = lambda p: p,
        vel_scale: Callable[[Velocity], Velocity] = lambda v: v, 
        acc_scale: Callable[[Acceleration], Acceleration] = lambda a: a) -> "Person":
        return Person(
            id=self.id,
            position=pos_scale(self.position),
            goal=self.goal.normalized(pos_scale),
            velocity=vel_scale(self.velocity) if self.velocity else None,
            acceleration=acc_scale(self.acceleration) if self.acceleration else None
        )
    
    def apply_kinematic_equation(self, delta_time: float) -> "Person":
        next_position, next_velocity= kinematic_equation(
            cur_positions=self.position,
            cur_velocities=self.velocity,
            delta_times=delta_time,
            cur_accelerations=self.acceleration
        )
        return Person(
            id=self.id,
            position=next_position,
            goal=self.goal,
            velocity=next_velocity
        )

    def get_individual_features(self) -> list[float]:
        dist_to_goal = (self.position - self.goal).magnitude()
        dir_to_goal = self.position.direction_to(self.goal)
        vel_towards_goal = self.velocity.dot(dir_to_goal)
        return [
            self.velocity.x,
            self.velocity.y,
            dist_to_goal,
            dir_to_goal.x,
            dir_to_goal.y,
            vel_towards_goal
        ]

    def to_dict(self) -> dict:
        return {
            "id": int(self.id),
            "position": self.position.save(),
            "goal": self.goal.save(),
            "velocity": self.velocity.save() if self.velocity else None,
            "acceleration": self.acceleration.save() if self.acceleration else None,
            "forces": self.forces.save() if self.forces else None,  # 🆕
        }

    @staticmethod
    def from_dict(data: dict) -> "Person":
        return Person(
            id=int(data["id"]),
            position=Point2D.load(data["position"]),
            goal=Line2D.load(data["goal"]),
            velocity=Velocity.load(data["velocity"]) if data["velocity"] else None,
            acceleration=Acceleration.load(data["acceleration"]) if data["acceleration"] else None,
            forces=ForceDecomposition.load(data.get("forces")) if data.get("forces") else None,  # 🆕
        )