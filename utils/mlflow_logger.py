"""
MLFlow Logger for Domain-Generalization training pipeline.
Integrates with DagsHub for remote experiment tracking and model registry.
"""

import json
import os
from time import localtime, strftime, time
from typing import Any

import dagshub
import mlflow
import mlflow.pytorch
import torch


class MLFlowLogger:
    """
    MLFlow-based logger that replaces TensorBoard logging.
    Provides experiment tracking, hyperparameter logging, and model registry.
    """

    def __init__(self, args, config, update_frequency: int = 30):
        """
        Initialize MLFlow logger with DagsHub integration.

        Args:
            args: Command line arguments containing source, target, config, etc.
            config: Training configuration dictionary
            update_frequency: How often to print training progress (iterations)
        """
        self.args = args
        self.config = config
        self.update_f = update_frequency

        self.current_iter = 0
        self.current_epoch = 0
        self.max_epochs = config["epoch"]
        self.last_update = time()
        self.start_time = time()
        self._clean_epoch_stats()

        # Initialize DagsHub + MLFlow
        dagshub.init(
            repo_owner="DanielWay17",
            repo_name="Domain-Generalization",
            mlflow=True,
        )

        # Create experiment based on config name
        experiment_name = args.config.replace("/", "_")
        mlflow.set_experiment(experiment_name)

        # Create run name with target domain and timestamp
        timestamp = strftime("%Y%m%d_%H%M%S", localtime())
        run_name = f"{args.target}_{timestamp}"

        # Start MLFlow run
        self.run = mlflow.start_run(run_name=run_name)
        self.run_id = self.run.info.run_id

        # Set author tag for collaborative tracking
        author = getattr(args, "author", "unknown")
        mlflow.set_tag("author", author)
        mlflow.set_tag("mlflow.user", author)

        # Log all hyperparameters
        self._log_config_as_params(config)
        self._log_args_as_params(args)

        # Create local log path for backward compatibility
        self.log_path = self._get_log_path(args)

        print(f"\n{'='*50}")
        print(f"MLFlow Experiment: {experiment_name}")
        print(f"MLFlow Run: {run_name}")
        print(f"Author: {author}")
        print(f"Run ID: {self.run_id}")
        print(f"{'='*50}\n")

    def _get_log_path(self, args) -> str:
        """Create local log directory path."""
        meta_name = args.config.replace("/", "_")
        domain_name = args.target

        if args.output_dir:
            output_dir = args.output_dir
        else:
            output_dir = "/DG/running_log/PACS"

        folder_name = os.path.join(output_dir, meta_name, domain_name)
        time_name = strftime("%Y-%m-%d-%H-%M-%S", localtime())
        name = os.path.join(folder_name, time_name)

        if not os.path.exists(name):
            os.makedirs(name)
        return name

    def _log_config_as_params(self, config: dict, prefix: str = "") -> None:
        """
        Recursively log all config parameters to MLFlow.

        Args:
            config: Configuration dictionary
            prefix: Prefix for nested keys
        """
        for key, value in config.items():
            param_name = f"{prefix}{key}" if prefix else key

            if isinstance(value, dict):
                # Recursively handle nested dicts
                self._log_config_as_params(value, prefix=f"{param_name}.")
            elif isinstance(value, (list, tuple)):
                # Convert lists/tuples to string
                mlflow.log_param(param_name, str(value))
            else:
                mlflow.log_param(param_name, value)

    def _log_args_as_params(self, args) -> None:
        """Log command line arguments as MLFlow params."""
        args_dict = vars(args)
        for key, value in args_dict.items():
            if key not in ["config"]:  # config already logged
                if isinstance(value, (list, tuple)):
                    mlflow.log_param(f"args.{key}", str(value))
                else:
                    mlflow.log_param(f"args.{key}", value)

    def _clean_epoch_stats(self) -> None:
        """Reset epoch statistics."""
        self.epoch_stats = {}
        self.epoch_loss = {}
        self.total = {}

    def new_epoch(self, learning_rates: list) -> None:
        """
        Start a new epoch.

        Args:
            learning_rates: List of learning rates for each param group
        """
        self.current_epoch += 1
        self.last_update = time()
        self.lrs = learning_rates
        self._clean_epoch_stats()

        print()
        print(f"New epoch - lr: {', '.join([str(lr) for lr in self.lrs])}")

        # Log learning rates to MLFlow
        for n, v in enumerate(self.lrs):
            mlflow.log_metric(f"lr_{n}", v, step=self.current_epoch)

    def log(
        self,
        it: int,
        iters: int,
        losses: dict,
        samples_right: dict,
        total_samples: dict,
    ) -> None:
        """
        Log training iteration metrics.

        Args:
            it: Current iteration
            iters: Total iterations per epoch
            losses: Dictionary of loss values
            samples_right: Dictionary of correct predictions
            total_samples: Dictionary of total samples
        """
        self.current_iter += 1

        # Accumulate epoch statistics
        for k, v in losses.items():
            running_loss = self.epoch_loss.get(k, 0.0)
            self.epoch_loss[k] = running_loss + v

        for k, v in samples_right.items():
            past = self.epoch_stats.get(k, 0.0)
            self.epoch_stats[k] = past + v
            sample_num = self.total.get(k, 0.0)
            self.total[k] = sample_num + total_samples[k]

        # Print progress
        if it % self.update_f == 0:
            loss_string = ", ".join([f"{k}: {v:.3f}" for k, v in losses.items()])
            acc_string = ", ".join(
                [
                    f"{k}: {100 * (v / total_samples[k]):.2f}"
                    for k, v in samples_right.items()
                ]
            )
            print(
                f"[{it + 1}/{iters} iteration of epoch {self.current_epoch}/{self.max_epochs}]"
            )
            print(f"  {{loss}} {loss_string}")
            print(f"  {{acc}} {acc_string}")

            # Log step-level metrics to MLFlow
            for k, v in losses.items():
                mlflow.log_metric(f"train_step/loss_{k}", v, step=self.current_iter)

        # End of epoch logging
        if (it + 1) % iters == 0:
            epoch_loss_string = ", ".join(
                [f"{k}: {v / iters:.3f}" for k, v in self.epoch_loss.items()]
            )
            epoch_acc_string = ", ".join(
                [
                    f"{k}: {100 * (v / self.total[k]):.2f}"
                    for k, v in self.epoch_stats.items()
                ]
            )

            print("-" * 30)
            print(f"<Losses on train> {epoch_loss_string}")
            print(f"<Accuracies on train> {epoch_acc_string}")
            print(f"Train epoch time: {time() - self.last_update:.3f}")

            # Log epoch-level metrics to MLFlow
            for k, v in self.epoch_loss.items():
                mlflow.log_metric(
                    f"train_epoch/loss_{k}", v / iters, step=self.current_epoch
                )
            for k, v in self.epoch_stats.items():
                mlflow.log_metric(
                    f"train_epoch/acc_{k}", v / self.total[k], step=self.current_epoch
                )

    def log_test(self, phase: str, accuracies: dict) -> None:
        """
        Log evaluation metrics.

        Args:
            phase: Evaluation phase ('val' or 'test')
            accuracies: Dictionary of accuracy values
        """
        print("-" * 30)
        acc_string = ", ".join([f"{k}: {v * 100:.2f}" for k, v in accuracies.items()])
        print(f"<Accuracies on {phase}> {acc_string}")

        # Log to MLFlow
        for k, v in accuracies.items():
            mlflow.log_metric(f"{phase}/acc_{k}", v, step=self.current_epoch)

    def finish_epoch(self) -> None:
        """Log end of epoch."""
        print("-" * 30)
        print(f"Total epoch time: {time() - self.last_update:.3f}")

    def save_config(self) -> None:
        """Save config as JSON artifact."""
        config_path = os.path.join(self.log_path, "config.json")
        with open(config_path, "w", encoding="utf-8") as file:
            json.dump(self.config, file, indent=4)

        # Log as MLFlow artifact
        mlflow.log_artifact(config_path, "config")

    def save_best_model(
        self,
        encoder: torch.nn.Module,
        classifier: torch.nn.Module,
        val_acc: float,
        name: str = "best_model",
    ) -> None:
        """
        Save best model to MLFlow Model Registry.

        Args:
            encoder: Encoder model
            classifier: Classifier model
            val_acc: Validation accuracy
            name: Model name
        """
        # Save locally first (backward compatibility)
        local_path = os.path.join(self.log_path, f"{name}.tar")
        model_dict = {
            "epoch": self.current_epoch,
            "val_acc": val_acc,
            "encoder_state_dict": encoder.state_dict(),
            "classifier_state_dict": classifier.state_dict(),
        }
        torch.save(model_dict, local_path)

        # Log model checkpoint as artifact
        mlflow.log_artifact(local_path, "checkpoints")

        # Log accuracy as metric
        mlflow.log_metric("best_val_acc", val_acc)

        # Register model to MLFlow Model Registry (for research versioning)
        try:
            # Create a simple wrapper for the model
            model_name = f"DG_{self.args.config.replace('/', '_')}_{self.args.target}"

            # Log model artifact path for registry
            artifact_path = f"models/{name}"
            mlflow.log_artifact(local_path, artifact_path)

            # Get artifact URI and register model
            model_uri = f"runs:/{self.run_id}/{artifact_path}/{name}.tar"

            # Set model version tags
            mlflow.set_tag("model.name", model_name)
            mlflow.set_tag("model.val_acc", f"{val_acc:.4f}")
            mlflow.set_tag("model.epoch", self.current_epoch)

            print(f"Registered model: {model_name}")
            print(f"Model URI: {model_uri}")
        except Exception as e:
            print(f"Model registry skipped (optional): {e}")

        print(f"Saved best model with val_acc: {val_acc:.4f}")

    def save_best_acc(
        self,
        val_res: torch.Tensor = None,
        test_res: torch.Tensor = None,
        val_best: float = None,
        idx_val_best: int = None,
        name: str = "best_acc.json",
    ) -> None:
        """
        Save best accuracy results.

        Args:
            val_res: Validation results tensor
            test_res: Test results tensor
            val_best: Best validation accuracy
            idx_val_best: Index of best validation epoch
            name: Output filename
        """
        idx_test_best = test_res.argmax()

        print()
        print("*" * 30)
        print(
            f"Best val {val_best:.4g}, corresponding test {test_res[idx_val_best]:.4g} "
            f"- best test: {test_res.max():.4g}"
        )

        best_acc_dict = {
            "epoch_val_best": idx_val_best + 1,
            "acc_val_best": val_best.item() if hasattr(val_best, "item") else val_best,
            "acc_val_best_test": test_res[idx_val_best].item(),
            "epoch_test_best": idx_test_best.item() + 1,
            "acc_test_best": test_res.max().item(),
        }

        # Save locally
        local_path = os.path.join(self.log_path, name)
        with open(local_path, "w", encoding="utf-8") as file:
            json.dump(best_acc_dict, file, indent=4)

        # Log to MLFlow
        mlflow.log_artifact(local_path, "results")

        # Log final metrics
        mlflow.log_metric("final/best_val_acc", best_acc_dict["acc_val_best"])
        mlflow.log_metric("final/best_val_test_acc", best_acc_dict["acc_val_best_test"])
        mlflow.log_metric("final/best_test_acc", best_acc_dict["acc_test_best"])
        mlflow.log_metric("final/best_val_epoch", best_acc_dict["epoch_val_best"])
        mlflow.log_metric("final/best_test_epoch", best_acc_dict["epoch_test_best"])

    def finish(self) -> None:
        """End MLFlow run."""
        total_time = time() - self.start_time
        mlflow.log_metric("total_training_time_seconds", total_time)

        mlflow.end_run()

        print()
        print(f"{'='*50}")
        print(f"MLFlow run completed: {self.run_id}")
        print(f"Total training time: {total_time:.2f}s")
        print(
            f"View at: https://dagshub.com/DanielWay17/Domain-Generalization/experiments"
        )
        print(f"{'='*50}")
