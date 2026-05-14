import pygame
import re
import os
import shutil
import imageio
import imageio.v3 as iio
import math
import sys
import uuid

from pygame import Surface
from typing import Optional
from PyQt6.QtCore import QThread, pyqtSignal
from concurrent.futures import ThreadPoolExecutor

from entities.vector2d import Point2D, closest_point_on_line
from entities.scene import Scene
from entities.person import Person
from entities.frame import Frame
from entities.obstacle import LineObstacle


class VideoMakerThread(QThread):
    """Background thread that runs the VideoMaker without blocking the UI."""
    finished_export = pyqtSignal(bool, str)

    def __init__(self, scene: Scene, output_dir: str, desc: str, base_color: tuple[int, int, int]):
        super().__init__()
        self.scene = scene
        self.output_dir = output_dir
        self.desc = desc
        self.base_color = base_color

    def run(self):
        try:
            maker = VideoMaker(output_dir=self.output_dir)
            maker.create(self.scene, desc=self.desc, draw_person_ids=False, base_color=self.base_color)
            self.finished_export.emit(True, "Success")
        except Exception as e:
            self.finished_export.emit(False, str(e))


class VideoMaker:
    """
    Video export class using Pygame. Adapted from the original code to visually adhere to the SimulationCanvas class.
    In the future, use of the already present SimulationCanvas would be more clean.

    """
    background_color: tuple[int, int, int] = (34, 139, 34)
    other_person_color: tuple[int, int, int] = (135, 206, 235)
    velocity_color: tuple[int, int, int] = (0, 0, 255)
    acceleration_color: tuple[int, int, int] = (255, 0, 0)
    obstacle_color: tuple[int, int, int] = (90, 90, 90)

    def __init__(
        self,
        target_screen_size: int = 1200,
        font_size: int = 24,
        circle_radius: int = 10,
        text_size: int = 20,
        vector_line_width: int = 2,
        arrow_size: int = 8,
        obstacle_line_width: int = 5,
        arrow_angle: float = math.pi / 6,
        output_dir: Optional[str] = "vids"
    ):
        self.target_screen_size = target_screen_size
        self.font_size = font_size
        self.circle_radius = circle_radius
        self.text_size = text_size
        self.vector_line_width = vector_line_width
        self.arrow_size = arrow_size
        self.obstacle_line_width = obstacle_line_width
        self.arrow_angle = arrow_angle
        self.output_dir = output_dir

        if self.output_dir:
            random_suffix = str(uuid.uuid4())
            self.output_dir_frames = os.path.join(self.output_dir, f'frames_{random_suffix}')
            os.makedirs(self.output_dir, exist_ok=True)
            os.makedirs(self.output_dir_frames)
        self.stop_export = False

    def world_to_screen(self, p: Point2D, min_pos: Point2D, spatial_scale: float, screen_height: int) -> Point2D:
        """Translates 2D world coordinates to Pygame screen space (inverting the Y-axis)."""
        sx = (p.x - min_pos.x) * spatial_scale
        sy = screen_height - ((p.y - min_pos.y) * spatial_scale)
        return Point2D(sx, sy)

    def draw_arrowhead(
        self,
        screen: Surface,
        start_pos: Point2D,
        end_pos: Point2D,
        color: tuple[int, int, int]
    ) -> None:
        """Draw an arrowhead at the end of a line."""
        angle = math.atan2(end_pos.y - start_pos.y, end_pos.x - start_pos.x)

        left_arrowhead = (
            end_pos.x - self.arrow_size * math.cos(angle + self.arrow_angle),
            end_pos.y - self.arrow_size * math.sin(angle + self.arrow_angle)
        )
        right_arrowhead = (
            end_pos.x - self.arrow_size * math.cos(angle - self.arrow_angle),
            end_pos.y - self.arrow_size * math.sin(angle - self.arrow_angle)
        )

        pygame.draw.line(screen, color, (end_pos.x, end_pos.y), left_arrowhead, 2)
        pygame.draw.line(screen, color, (end_pos.x, end_pos.y), right_arrowhead, 2)

    def draw_labels(
            self,
            screen: Surface,
            labels: list[tuple[str, tuple[int, int, int]]],
            font: pygame.font.Font
    ) -> None:
        """Draw color labels for the visualization."""
        for i, (label, color) in enumerate(labels):
            label_surface = font.render(label, True, color)
            screen.blit(label_surface, (10, 10 + i * 20))

    def draw_person(
        self,
        screen: Surface,
        person: Person,
        color: tuple[int, int, int],
        min_pos: Point2D,
        spatial_scale: float,
        draw_id: bool = False,
        draw_arrows: bool = False
    ) -> None:
        """Draw a single person with their velocity and acceleration vectors."""

        screen_height = screen.get_height()
        torso_r = max(2.0, 0.12 * spatial_scale)
        shoulder_r = max(1.5, 0.085 * spatial_scale)
        shoulder_dist = 0.12

        if person.velocity and person.velocity != Point2D(0.0, 0.0):
            diff = person.velocity
        else:
            diff = closest_point_on_line(person.position, person.goal.p1, person.goal.p2) - person.position

        u = Point2D(-diff.y, diff.x).normalize()
        
        left_shoulder_pos = person.position + u * shoulder_dist
        right_shoulder_pos = person.position - u * shoulder_dist
        pos_screen = self.world_to_screen(person.position, min_pos, spatial_scale, screen_height)
        left_screen = self.world_to_screen(left_shoulder_pos, min_pos, spatial_scale, screen_height)
        right_screen = self.world_to_screen(right_shoulder_pos, min_pos, spatial_scale, screen_height)

        pygame.draw.circle(screen, color, pos_screen.to_tuple(), torso_r)
        pygame.draw.circle(screen, color, left_screen.to_tuple(), shoulder_r)
        pygame.draw.circle(screen, color, right_screen.to_tuple(), shoulder_r)

        if draw_id:
            font = pygame.font.Font(None, self.font_size)
            id_surface = font.render(str(person.id), True, (0, 0, 0))  # Render ID as black text
            id_rect = id_surface.get_rect(center=pos_screen.to_tuple())
            screen.blit(id_surface, id_rect)

        if person.goal:
            if person.goal.p1 == person.goal.p2:
                scaled_goal = self.world_to_screen(person.goal.p1, min_pos, spatial_scale, screen_height)
                pygame.draw.rect(
                    screen,
                    color,
                    pygame.Rect(
                        scaled_goal.x - self.circle_radius / 2,
                        scaled_goal.y - self.circle_radius / 2,
                        self.circle_radius,
                        self.circle_radius
                    )
                )
            else:
                pygame.draw.line(
                    screen,
                    color,
                    self.world_to_screen(person.goal.p1, min_pos, spatial_scale, screen_height).to_tuple(),
                    self.world_to_screen(person.goal.p2, min_pos, spatial_scale, screen_height).to_tuple(),
                    width=self.circle_radius
                )

        if draw_arrows:
            vectors = [
                (person.velocity, self.velocity_color),
                (person.acceleration, self.acceleration_color)
            ]
            vectors = [(vector, color) for vector, color in vectors if vector is not None]

            for vector, vec_color in vectors:
                end_pos_world = person.position + vector
                end_pos_screen = self.world_to_screen(end_pos_world, min_pos, spatial_scale, screen_height)
                pygame.draw.line(
                    screen,
                    vec_color,
                    pos_screen.to_tuple(),
                    end_pos_screen.to_tuple(),
                    self.vector_line_width
                )
                self.draw_arrowhead(screen, pos_screen, end_pos_screen, vec_color)

    def draw_obstacles(
        self,
        screen: Surface,
        obstacles: list[LineObstacle],
        min_pos: Point2D,
        spatial_scale: float
    ) -> None:
        screen_height = screen.get_height()
        for obstacle in obstacles:
            p1_screen = self.world_to_screen(obstacle.p1, min_pos, spatial_scale, screen_height).to_tuple()
            p2_screen = self.world_to_screen(obstacle.p2, min_pos, spatial_scale, screen_height).to_tuple()

            pygame.draw.line(
                screen,
                self.obstacle_color,
                p1_screen,
                p2_screen,
                width=self.obstacle_line_width
            )

    def setup_screen(self, scene: Scene, min_pos: Point2D, max_pos: Point2D) -> tuple[Surface, float]:
        """Set up the pygame screen and scaling factor based on scene dimensions."""
        bbox_size = max_pos - min_pos
        spatial_scale = self.target_screen_size / max(bbox_size.x, bbox_size.y)
        screen_res = (int(bbox_size.x * spatial_scale), int(bbox_size.y * spatial_scale))
        screen = pygame.display.set_mode(screen_res)
        screen.fill(self.background_color)
        pygame.display.flip()
        pygame.display.set_caption(
            f"Scene {scene.id}; Scale 1:{spatial_scale:.0f}; Res: {screen_res[0]}x{screen_res[1]}")
        return screen, spatial_scale

    def draw_frame(
        self,
        screen: Surface,
        frame_number: int,
        frame: Frame,
        min_pos: Point2D,
        spatial_scale: float,
        draw_person_ids: bool = False,
        draw_person_arrows: bool = True,
        base_color: tuple[int, int, int] = (0, 0, 0)
    ) -> None:
        """Draw all persons and obstacles for a single frame."""
        for person_id, person in frame.persons.items():
            self.draw_person(screen, person, base_color, min_pos, spatial_scale, draw_id=draw_person_ids, draw_arrows=draw_person_arrows)
        self.draw_obstacles(screen, frame.obstacles, min_pos, spatial_scale)

        if self.output_dir:
            pygame.image.save(screen, os.path.join(self.output_dir_frames, f"frame_{frame_number}.png"))

    def draw_scene(
        self,
        scene: Scene,
        draw_person_ids: bool = False,
        draw_person_arrows: bool = True,
        time_scale: float = 1.0,
        base_color: tuple[int, int, int] = (0, 0, 0)
    ) -> None:
        """Initialize and display the scene frame by frame."""
        pygame.init()
        min_pos, max_pos = scene.bounding_box
        screen, spatial_scale = self.setup_screen(scene, min_pos, max_pos)
        clock = pygame.time.Clock()
        scaled_fps = float(scene.fps * time_scale)

        for frame_number, frame in scene.frames.items():
            self.draw_frame(screen, frame_number, frame, min_pos, spatial_scale, draw_person_ids=draw_person_ids, draw_person_arrows=draw_person_arrows, base_color=base_color)
            pygame.display.flip()
            clock.tick(scaled_fps)
            screen.fill(self.background_color)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.stop_export = True
                    return

    def _create_mp4(self, scene_id: str, duration: float = 0.1, desc: Optional[str] = None) -> None:
        # Numerical sort using regex
        def numerical_sort(value: str):
            filename = os.path.basename(value)  # Extract the filename
            match = re.search(r'(\d+)', filename)  # Find numbers in the filename
            return int(match.group()) if match else float('inf')  # Use infinity if no number is found

        # List and sort frame files
        frame_files = sorted(
            [os.path.join(self.output_dir_frames, f) for f in os.listdir(self.output_dir_frames) if f.endswith('.png')],
            key=numerical_sort
        )

        # MP4 filename
        mp4_filename = os.path.join(
            self.output_dir, f"scene_{scene_id}" + (f"_{desc}" if desc else "") + ".mp4"
        )

        # Write frames to video
        with imageio.get_writer(mp4_filename, fps=1 / duration, quality=10, macro_block_size=2) as writer:
            with ThreadPoolExecutor() as executor:
                for frame in executor.map(iio.imread, frame_files):
                    writer.append_data(frame)

        # Clean up frames directory
        shutil.rmtree(self.output_dir_frames)
        print(f"MP4 saved as {mp4_filename}")

    def create(
        self,
        scene: Scene,
        desc: Optional[str] = None,
        draw_person_ids: bool = False,
        draw_person_arrows: bool = True,
        time_scale: float = 1.0,
        base_color: tuple[int, int, int] = (0, 0, 0)
    ) -> None:
        self.draw_scene(scene, draw_person_ids=draw_person_ids, draw_person_arrows=draw_person_arrows, time_scale=time_scale, base_color=base_color)
        pygame.quit()

        if self.stop_export:
            if self.output_dir_frames and os.path.exists(self.output_dir_frames):
                shutil.rmtree(self.output_dir_frames)
            raise InterruptedError("Video export was cancelled.")

        if self.output_dir:
            duration = 1 / (scene.fps * time_scale)
            self._create_mp4(scene.id, duration=duration, desc=desc)
