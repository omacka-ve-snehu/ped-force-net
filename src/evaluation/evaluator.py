import matplotlib
import shapely

from entities.scene import Scene
from entities.vector2d import Point2D
from evaluation.measurement_area import MeasurementArea
from evaluation.measurement_line import MeasurementLine
from models.predictor import Predictor
from typing import Any
import torch
from torch import Tensor
import numpy as np
from evaluation.frame_evaluator import FrameEvaluator
from evaluation.flow_curve import FlowCurveEvaluator
import torchmetrics
from torchmetrics.functional.regression.mae import _mean_absolute_error_update

class Evaluator:
    class OneStepMAE(torchmetrics.MeanAbsoluteError):
        def __init__(self, step_dim_id: int, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.dim = step_dim_id
        
        def update(self, preds: Tensor, target: Tensor) -> None:
            sum_abs_error, num_obs = _mean_absolute_error_update(preds[:, self.dim, :].contiguous(), target[:, self.dim, :].contiguous(), num_outputs = 1)
            self.sum_abs_error += sum_abs_error
            self.total += num_obs

    def _max_error_update(preds: Tensor, target: Tensor) -> Tensor:
        """Compute the element-wise maximum error."""
        return torch.max(torch.abs(preds - target))

    class OneStepMaxError(torchmetrics.Metric):
        def __init__(self, step_dim_id: int, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.dim = step_dim_id
            self.add_state("max_error", default=torch.tensor(0.0), dist_reduce_fx="max")

        def update(self, preds: Tensor, target: Tensor) -> None:
            """Update the state with new predictions and targets."""
            current_max_error = torch.max(torch.abs(preds[:, self.dim, :] - target[:, self.dim, :]))
            self.max_error = torch.max(self.max_error, current_max_error)

        def compute(self) -> Tensor:
            """Return the maximum error."""
            return self.max_error

    def __init__(self):
        self.frame_evaluator = FrameEvaluator() 

    def evaluate_scene(self, scene: Scene, agent_coll_thr: float = 0.2, obstacle_coll_thr: float = 0.07) -> dict[str, float]:
        return self.frame_evaluator.evaluate_frames(
            scene.frames, 
            agent_coll_thr=agent_coll_thr,
            obstacle_coll_thr=obstacle_coll_thr,
        )

    def evaluate_force_magnitudes(self, scene: Scene) -> dict[str, float]:
        magnitudes = [
            p.acceleration.magnitude()
            for frame in scene.frames.values()
            for p in frame.persons.values()
            if p.acceleration is not None
        ]
        return {
            "force_mean": float(np.mean(magnitudes)) if magnitudes else 0.0,
            "force_std": float(np.std(magnitudes)) if magnitudes else 0.0,
            "force_max": float(np.max(magnitudes)) if magnitudes else 0.0,
        }

    def evaluate_force_deviation(self, scene_a: Scene, scene_b: Scene) -> dict[str, float]:
        from scipy.spatial.distance import cosine
        l2s, coss = [], []
        for t in scene_a.frames:
            frame_a, frame_b = scene_a.frames[t], scene_b.frames.get(t)
            if not frame_b: continue
            for pid in frame_a.persons:
                acc_a = frame_a.persons[pid].acceleration
                acc_b = frame_b.persons.get(pid, None)
                if acc_a and acc_b and acc_b.acceleration:
                    v1 = np.array([acc_a.x, acc_a.y])
                    v2 = np.array([acc_b.acceleration.x, acc_b.acceleration.y])
                    l2s.append(np.linalg.norm(v1 - v2))
                    coss.append(cosine(v1, v2))
        return {
            "force_L2": float(np.mean(l2s)) if l2s else 0.0,
            "force_cosine": float(np.mean(coss)) if coss else 0.0,
        }

    def evaluate_individual_ADE_FDE(self, scene_gt: Scene, scene_pred: Scene) -> dict[str, float]:
        ped_errors = []
        for pid in scene_gt.get_all_person_ids():
            gt_traj = {
                f_num: frame.persons[pid].position
                for f_num, frame in scene_gt.frames.items() if pid in frame.persons
            }
            pred_traj = {
                f_num: frame.persons[pid].position
                for f_num, frame in scene_pred.frames.items() if pid in frame.persons
            }

            common_frames = sorted(list(set(gt_traj.keys()).intersection(set(pred_traj.keys()))))

            if not common_frames:
                continue  # skip if one is missing

            dists = []
            for f_num in common_frames:
                dists.append((gt_traj[f_num] - pred_traj[f_num]).magnitude())

            if dists:
                ped_errors.append((np.mean(dists), dists[-1]))

        if not ped_errors:
            return {"ADE_ped_mean": 0.0, "ADE_ped_std": 0.0, "FDE_ped_mean": 0.0, "FDE_ped_std": 0.0}

        ades, fdes = zip(*ped_errors)
        return {
            "ADE_ped_mean": float(np.mean(ades)),
            "ADE_ped_std": float(np.std(ades)),
            "FDE_ped_mean": float(np.mean(fdes)),
            "FDE_ped_std": float(np.std(fdes)),
        }

    def evaluate_min_distances(self, scene: Scene) -> dict[str, float]:
        min_dists = []
        for frame in scene.frames.values():
            persons = list(frame.persons.values())
            for i, p1 in enumerate(persons):
                dists = [
                    np.linalg.norm(p1.position - p2.position)
                    for j, p2 in enumerate(persons) if i != j
                ]
                if dists:
                    min_dists.append(min(dists))
        return {
            "min_dist_mean": float(np.mean(min_dists)) if min_dists else 0.0,
            "min_dist_std": float(np.std(min_dists)) if min_dists else 0.0,
            "min_dist_min": float(np.min(min_dists)) if min_dists else 0.0,
        }

    def evaluate_flow_curve(self, scene: Scene, flow_rect: tuple[float], flow_axis: tuple[float]) -> dict[str, float]:
        flow_eval = FlowCurveEvaluator(
            rect=flow_rect,
            axis=flow_axis
        )
        return flow_eval.evaluate_flow_curve(scene)

    def compute_predicted_forces(
        self,
        scene: Scene,
        predictor: Predictor,
    ) -> Scene:
        """Compute and attach predicted accelerations (forces) and decompositions."""
        from entities.frame import Frames
        new_frames = {}

        for t, frame in scene.frames.items():
            if not frame.persons:
                new_frames[t] = frame
                continue

            preds = predictor.predict(frame, return_decomposition=True)

            persons_with_forces = {
                pid: person.replace(**preds)
                for pid, person in frame.persons.items()
                for pred in [preds.get(pid, dict())]
                if "acceleration" in pred
            }

            new_frames[t] = frame.__class__(
                number=frame.number,
                persons=persons_with_forces,
                obstacles=frame.obstacles,
            )

        return Scene(
            id=f"{scene.id}_pred_forces",
            frames=Frames(new_frames),
            bounding_box=scene.bounding_box,
            fps=scene.fps,
            frame_step=scene.frame_step,
            tag=scene.tag,
        )

    def evaluate_collision_vs_threshold(
        self,
        scene: Scene,
        thresholds: list[float] | np.ndarray,
    ) -> dict[str, np.ndarray]:
        """
        Compute how agent and obstacle collision counts vary with threshold.

        Returns:
            dict with keys:
              'thresholds', 'agent_collisions', 'obstacle_collisions'
        """
        agent_counts, obstacle_counts = [], []
        for thr in thresholds:
            metrics = self.frame_evaluator.evaluate_frames(
                scene.frames,
                agent_coll_thr=thr,
                obstacle_coll_thr=thr,
            )
            agent_counts.append(metrics["agent_collisions"])
            obstacle_counts.append(metrics["obstacle_collisions"])

        return {
            "thresholds": np.asarray(thresholds, dtype=float),
            "agent_collisions": np.asarray(agent_counts, dtype=float),
            "obstacle_collisions": np.asarray(obstacle_counts, dtype=float),
        }

    def evaluate_measurement_area(
        self,
        scene: Scene,
        measurement_rect: tuple[Point2D, Point2D] | None = None,
        flow_direction: Point2D = None,
        min_size: float = 0.0,
        idx: int = -1
    ) -> MeasurementArea:
        """Wrapper function for initializing and evaluating measurement area."""
        if measurement_rect is None:
            measurement_rect = scene.bounding_box

        frames = scene.frames
        if idx == -1 and not MeasurementArea.is_static(frames):
            raise ValueError(f"Obstacles of measurement area are not static, please specify a frame index (0 to {len(frames) - 1})")
        elif idx >= len(frames):
            raise ValueError(f"Index {idx} is out of range")
        elif idx != -1:
            frames = list(scene.frames.values())[idx]

        measurement_area = MeasurementArea(measurement_rect=measurement_rect, min_size=min_size, flow_direction=flow_direction)
        measurement_area.compute_measures(frames)
        return measurement_area

    def evaluate_measurement_line(
        self,
        scene: Scene,
        measurement_line: tuple[Point2D, Point2D],
        mode: str = 'all'
    ) -> MeasurementLine:
        """Wrapper function for initializing and evaluating measurement line."""
        measurement_line = MeasurementLine(measurement_line)
        measurement_line.compute_crossings(scene.frames, mode)
        return measurement_line

    def cumulative_plot(
        self,
        axes: matplotlib.axes.Axes,
        cumulative_crossings: np.ndarray,
        **kwargs: Any
    ):
        x = np.arange(len(cumulative_crossings))
        axes.step(x, cumulative_crossings, where='post', **kwargs)

        axes.set_xlabel('Frame')
        axes.set_ylabel('N pedestrians')
        return axes

    def plot_time_gaps_pdf(
        self,
        axes: matplotlib.axes.Axes,
        delta_ts: np.ndarray,
        bin_width: float,
        show_hist: bool = False,
        **kwargs: Any
    ):
        from scipy.stats import gaussian_kde
        if show_hist:
            hist_kwargs = {k: kwargs.pop(k) for k in ['alpha', 'label', 'histtype', 'edgecolor', 'facecolor'] if k in kwargs}
            xbins = np.arange(0.0, max(delta_ts) + bin_width, bin_width)
            axes.hist(delta_ts, bins=xbins, density=True, **hist_kwargs)

        kde = gaussian_kde(delta_ts, bw_method=kwargs.pop('bw_method', None))
        xpdf = np.linspace(0.0, max(delta_ts), 300)
        axes.plot(xpdf, kde(xpdf), **kwargs)

        axes.set_xlabel(r'Time gaps $\tau$')
        axes.set_ylabel(r'pdf($\tau$)')

        return axes

    def plot_smoothed(
        self,
        axes: matplotlib.axes.Axes,
        y: np.ndarray,
        window_size: int = 5,
        **kwargs: Any
    ):
        x = np.arange(len(y))

        kernel = np.ones(window_size) / window_size
        smoothed = np.convolve(y, kernel, mode='same')

        axes.plot(x, smoothed, **kwargs)
        return axes

    def plot_measurement_profile(
        self,
        axes: matplotlib.axes.Axes,
        measure_array: np.ndarray,
        measurement_area: MeasurementArea,
        **kwargs: Any,
    ) -> matplotlib.axes.Axes:
        axes = self.plot_scene(axes, measurement_area)
        minx, miny, maxx, maxy = measurement_area.get_bounds()
        is_vector = measure_array.ndim == 3

        if is_vector:
            u = measure_array[:, :, 0]  # x-components
            v = measure_array[:, :, 1]  # y-components

            n_rows, n_cols = u.shape
            xs = np.linspace(minx, maxx, n_cols, endpoint=False) + (maxx - minx) / (2 * n_cols)
            ys = np.linspace(miny, maxy, n_rows, endpoint=False) + (maxy - miny) / (2 * n_rows)
            X, Y = np.meshgrid(xs, ys)

            valid = ~(np.isnan(u) & np.isnan(v))
            plt = axes.quiver(
                X[valid], Y[valid],
                u[valid], v[valid],
                np.clip(np.linalg.norm(measure_array, axis=-1)[valid], kwargs.pop('vmin', -np.inf), kwargs.pop('vmax', np.inf)),
                cmap=kwargs.pop('cmap', 'Spectral_r'),
                angles='xy', scale_units='xy', scale=1,
                zorder=3
            )
        else:
            plt = axes.imshow(
                measure_array,
                cmap=kwargs.pop('cmap', 'Spectral_r'),
                extent=(minx, maxx, miny, maxy),
                vmin=kwargs.pop('vmin', np.nanmin(measure_array)),
                vmax=kwargs.pop('vmax', np.nanmax(measure_array)),
                origin='lower',
                zorder=0
            )
        cbar = axes.get_figure().colorbar(plt, ax=axes, fraction=kwargs.pop('fraction', 0.05), pad=kwargs.pop('pad', 0.05), location=kwargs.pop('location', 'right'))
        cbar.set_label(label=kwargs.pop('label', ''), labelpad=kwargs.pop('labelpad', 4), fontsize=kwargs.pop('fontsize', 10))

        return axes

    def plot_fundamental_diagram(
        self,
        axes: matplotlib.axes.Axes,
        x: np.ndarray,
        y: np.ndarray,
        bin_width: float = 0.4,
        **kwargs: Any
    ):
        """Plots a fundamental diagram binned by density (only for speed-density and flow-density relations)"""
        max_x = x.max() + bin_width
        bins = np.arange(0, max_x, bin_width)
        mids = (bins[:-1] + bins[1:]) / 2
        y_binned = []
        for left, right in zip(bins[:-1], bins[1:]):
            selection = (x >= left) & (x <= right)
            y_binned.append(np.nanmean(y[selection]) if np.any(selection) else np.nan)
        y_binned = np.array(y_binned)

        axes.plot(mids, y_binned, **kwargs)
        return axes

    def plot_trajectories(
        self,
        axes: matplotlib.axes.Axes,
        scene: Scene,
        **kwargs: Any
    ):
        axes = self.plot_scene(axes, scene)
        trajectories = scene.frames.to_trajectories()
        alpha=kwargs.pop('trajectory_alpha', 1.0)
        color=kwargs.pop('trajectory_color', 'red')
        linewidth=kwargs.pop('trajectory_linewidth', 1)
        for trajectory in trajectories.values():
            trajectory_x, trajectory_y = [], []
            for person in trajectory.records.values():
                trajectory_x.append(person.position.x)
                trajectory_y.append(person.position.y)
            axes.plot(
                trajectory_x,
                trajectory_y,
                alpha=alpha,
                color=color,
                linewidth=linewidth,
                zorder=2,
                **kwargs
            )

        return axes

    def plot_scene(
        self,
        axes: matplotlib.axes.Axes,
        scene: Scene | MeasurementArea,
        **kwargs: Any
    ):
        minx, miny, maxx, maxy = scene.get_bounds()
        marginx = (maxx - minx) * 0.05
        marginy = (maxy - miny) * 0.05
        axes.set_xlim(minx - marginx, maxx + marginx)
        axes.set_ylim(miny - marginy, maxy + marginy)
        axes.set_aspect('equal')

        obstacles = scene.get_obstacles()
        if isinstance(obstacles, list):
            lines = [shapely.LineString([l.p1.to_tuple(), l.p2.to_tuple()]) for l in obstacles]
            polygons = list(shapely.polygonize(lines).geoms)
            obstacles = shapely.MultiPolygon(polygons)

        for polygon in obstacles.geoms:
            x, y = polygon.exterior.xy
            axes.fill(x, y, edgecolor=kwargs.pop("edgecolor", "black"), facecolor=kwargs.pop("facecolor", "white"), linewidth=kwargs.pop("linewidth", 1), zorder=1)

        return axes
