#!/usr/bin/env python3
import os
import torch
import torchmetrics
from entities.batched_frames import BatchedFrames

class TrainableModule(torch.nn.Module):
    """A simple Keras-like module for training with raw PyTorch.

    The module provides fit/evaluate/predict methods, computes loss and metrics,
    and generates both TensorBoard and console logs. By default, it uses GPU
    if available, and CPU otherwise. Additionally, it offers a Keras-like
    initialization of the weights.

    The current implementation supports models with either single input or
    a tuple of inputs; however, only one output is currently supported.
    """
    from torch.utils.tensorboard import SummaryWriter as _SummaryWriter
    from time import time as _time
    from tqdm import tqdm as _tqdm

    def configure(
        self,
        *,
        optimizer=None,
        schedule=None,
        loss=None,
        metrics={},
        logdir=None,
        device="cpu",
        **kwargs
    ):
        """Configure the module process.

        - `optimizer` is the optimizer to use for training;
        - `schedule` is an optional learning rate scheduler used after every batch;
        - `loss` is the loss function to minimize;
        - `metrics` is a dictionary of additional metrics to compute;
        - `logdir` is an optional directory where TensorBoard logs should be written;
        - `device` is the device to use; when "auto", `cuda` is used when available, `cpu` otherwise.
        - `**kwargs` any additional keyword arguments to pass to child class
        """
        self.optimizer = optimizer
        self.schedule = schedule
        self.loss, self.loss_metric = loss, torchmetrics.MeanMetric(nan_strategy="disable")
        self.metrics = torchmetrics.MetricCollection(metrics)
        self.logdir, self._writers = logdir, {}
        self.device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
        self.scaler = torch.amp.GradScaler(device=str(self.device))
        for k, v in kwargs.items():
            setattr(self, k, v)

        self.to(self.device)

    def load_weights(self, path, device="auto"):
        """Load the model weights from the given path."""
        self.load_state_dict(torch.load(path, map_location="cpu"))
        self.device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
        self.to(self.device)

    def save_weights(self, path):
        """Save the model weights to the given path."""
        state_dict = self.state_dict()
        torch.save(state_dict, path)

    def fit(self, dataloader, epochs, dev=None, callbacks=[], verbose=1):
        """Train the model on the given dataset.

        - `dataloader` is the training dataset, each element a pair of inputs and an output;
          the inputs can be either a single tensor or a tuple of tensors;
        - `dev` is an optional development dataset;
        - `epochs` is the number of epochs to train;
        - `callbacks` is a list of callbacks to call after each epoch with
          arguments `self`, `epoch`, and `logs`;
        - `verbose` controls the verbosity: 0 for silent, 1 for persistent progress bar,
          2 for a progress bar only when writing to a console.
        """
        logs = {}
        for epoch in range(epochs):
            self.train()
            self.loss_metric.reset()
            self.metrics.reset()
            start = self._time()
            epoch_message = f"Epoch={epoch+1}/{epochs}"
            data_and_progress = self._tqdm(
                dataloader, epoch_message, unit="batch", leave=False, disable=None if verbose == 2 else not verbose)

            for step, (xs_tuple, ys) in enumerate(data_and_progress):
                xs = BatchedFrames(*xs_tuple).to(self.device, non_blocking=True)
                ys = ys.to(self.device, non_blocking=True)
                if verbose == 1 and step%25 == 0:
                    logs = self.train_step(xs, ys, return_logs=True)
                    message = [epoch_message] + [f"{k}={v:#.{0<abs(v)<2e-4 and '3g' or '4f'}}" for k, v in logs.items()]
                    data_and_progress.set_description(" ".join(message), refresh=False)
                else:
                    self.train_step(xs, ys)

            logs = {"loss": self.loss_metric.compute()} | ({"lr": self.schedule.get_last_lr()[0]} if self.schedule else {})
            metrics_dict = self.metrics.compute()
            logs |= {k: v.item() for k, v in metrics_dict.items()}
            if dev is not None:
                logs |= {"dev_" + k: v for k, v in self.evaluate(dev, verbose=0).items()}
            for callback in callbacks:
                callback(self, epoch, logs)
            self.add_logs("train", {k: v for k, v in logs.items() if not k.startswith("dev_")}, epoch + 1)
            self.add_logs("dev", {k[4:]: v for k, v in logs.items() if k.startswith("dev_")}, epoch + 1)
            verbose and print(epoch_message, "{:.1f}s".format(self._time() - start),
                              *[f"{k}={v:#.{0<abs(v)<2e-4 and '3g' or '4f'}}" for k, v in logs.items()])
        return logs

    def train_step(self, xs, ys, return_logs: bool = False):
        """An overridable method performing a single training step.

        A dictionary with the loss and metrics should be returned."""
        self.optimizer.zero_grad(set_to_none=True)
        if getattr(self, "augmentation", 0) > 0:
            ys = xs.apply_augmentation(ys)

        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=str(self.device), dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
            y_pred = self.forward(xs)
            loss = self.compute_loss(y_pred, ys, xs)
        unscaled_loss = loss.detach()
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        with torch.no_grad():
            self.schedule is not None and self.schedule.step()
            self.loss_metric.update(unscaled_loss)
            self.compute_metrics(y_pred, ys, xs)
            if return_logs:
                logs = {"loss": self.loss_metric.compute()}
                if self.schedule:
                    logs["lr"] = self.schedule.get_last_lr()[0]
                if hasattr(self.loss, "get_last_logs"):
                    logs.update(self.loss.get_last_logs())
                return logs
            return None

    def compute_loss(self, y_pred, y, xs):
        """Compute the loss of the model given the inputs, predictions, and target outputs."""
        return self.loss(y_pred, y, xs)

    def compute_metrics(self, y_pred, y, xs):
        """Compute and return metrics given the inputs, predictions, and target outputs."""
        if isinstance(y_pred, tuple):
            y_pred = y_pred[0]  # check if the model returns distances as well
        self.metrics.update(y_pred, y)
        return None if self.training else self.metrics.compute()

    def evaluate(self, dataloader, verbose=1):
        """An evaluation of the model on the given dataset.

        - `dataloader` is the dataset to evaluate on, each element a pair of inputs
          and an output, the inputs either a single tensor or a tuple of tensors;
        - `verbose` controls the verbosity: 0 for silent, 1 for a single message."""
        self.eval()
        self.loss_metric.reset()
        self.metrics.reset()
        for xs_tuple, ys in dataloader:
            xs = BatchedFrames(*xs_tuple).to(self.device, non_blocking=True)
            ys = ys.to(self.device, non_blocking=True)
            logs = self.test_step(xs, ys)
        verbose and print("Evaluation", *[f"{k}={v:#.{0<abs(v)<2e-4 and '3g' or '4f'}}" for k, v in logs.items()])
        return logs

    def test_step(self, xs, ys):
        """An overridable method performing a single evaluation step.

        A dictionary with the loss and metrics should be returned."""
        with torch.no_grad():
            y_pred = self.forward(xs)
            self.loss_metric.update(self.compute_loss(y_pred, ys, xs))
            return {"loss": self.loss_metric.compute()} | self.compute_metrics(y_pred, ys, xs)

    def predict(self, dataloader, as_numpy=True, device=None):
        """Compute predictions for the given dataset.

        - `dataloader` is the dataset to predict on, each element either
          directly the input or a tuple whose first element is the input;
          the input can be either a single tensor or a tuple of tensors;
        - `as_numpy` is a flag controlling whether the output should be
          converted to a numpy array or kept as a PyTorch tensor.

        The method returns a Python list whose elements are predictions
        of the individual examples. Note that if the input was padded, so
        will be the predictions, which will then need to be trimmed."""
        self.eval()
        predictions = []
        for batch in dataloader:
            xs_tuple = batch[0] if isinstance(batch, tuple) else batch
            xs = BatchedFrames(*xs_tuple)
            if device is not None:
                xs = xs.to(device, non_blocking=True)
            predictions.extend(self.predict_step(xs, as_numpy=as_numpy))
        return predictions

    def predict_step(self, xs, as_numpy=True):
        """An overridable method performing a single prediction step."""
        with torch.no_grad():
            batch = self.forward(*xs)
            if isinstance(batch, list):
                batch = torch.stack(batch)
            return batch.numpy(force=True) if as_numpy else batch

    def writer(self, writer):
        """Possibly create and return a TensorBoard writer for the given name."""
        if writer not in self._writers:
            self._writers[writer] = self._SummaryWriter(os.path.join(self.logdir, writer))
        return self._writers[writer]

    def add_logs(self, writer, logs, step):
        """Log the given dictionary to TensorBoard with a given name and step number."""
        if logs and self.logdir:
            for key, value in logs.items():
                self.writer(writer).add_scalar(key, value, step)
            self.writer(writer).flush()

    @staticmethod
    def keras_init(module):
        """Initialize weights using the Keras defaults."""
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d,
                               torch.nn.ConvTranspose1d, torch.nn.ConvTranspose2d, torch.nn.ConvTranspose3d)):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        if isinstance(module, (torch.nn.Embedding, torch.nn.EmbeddingBag)):
            torch.nn.init.uniform_(module.weight, -0.05, 0.05)
        if isinstance(module, (torch.nn.RNNBase, torch.nn.RNNCellBase)):
            for name, parameter in module.named_parameters():
                "weight_ih" in name and torch.nn.init.xavier_uniform_(parameter)
                "weight_hh" in name and torch.nn.init.orthogonal_(parameter)
                "bias" in name and torch.nn.init.zeros_(parameter)
                if "bias" in name and isinstance(module, (torch.nn.LSTM, torch.nn.LSTMCell)):
                    parameter.data[module.hidden_size:module.hidden_size * 2] = 1
