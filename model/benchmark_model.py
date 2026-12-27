from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional
from torch import Tensor
import torch
import torch.nn as nn


@dataclass
class ModelOutput:
    """
    Outputs produced by a model.

    Attributes:
        segmentation_logits (Tensor): Segmentation logits shaped (B, 1, H, W).

        segmentation_probabilities (Tensor): Effective segmentation probabilities (B,1,H,W) of the model, values in [0,1].

        classification_logits (Optional[Tensor]): Classification logits (B,1) for a single-logit binary head, (B,2) for a two-logit binary head. Defaults to None.

        classification_probabilities (Optional[Tensor]): Always (B,), values in [0,1]. Defaults to None.

        extras (dict[str, Any]): Additional model-specific outputs, such as tensors used for loss.
    """

    segmentation_logits: Tensor
    segmentation_probabilities: Tensor

    classification_logits: Optional[Tensor] = None
    classification_probabilities: Optional[Tensor] = None

    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LossOutput:
    """
    Loss values produced for a batch.

    Attributes:

        loss (Optional[Tensor]): Scalar loss used for backpropagation and logging.

        loss_dict (dict[str, Tensor]): Additional loss components to log.

        accumulation_terms (dict[str, Tensor]): Differentiable, weighted batch
            means used for per-term gradient accumulation. Models opt in by
            providing an `accumulation_counts(mask)` method that returns the
            matching scalar denominators from targets alone. The term names and
            their order must be stable across batches and ranks. Use zero
            for a term with no eligible entries in the batch.
    """

    loss: Optional[Tensor] = None
    loss_dict: Dict[str, Tensor] = field(default_factory=dict)
    accumulation_terms: Dict[str, Tensor] = field(default_factory=dict)


class BenchmarkModel(nn.Module, ABC):
    """
    Base class for model integration into the benchmark framework.

    A model is divided into four stages:

    1. preprocess:
        Optional input transformation before inference.
        Examples:
        - resizing
        - normalization
        - padding

    2. backbone:
        Main model computation producing raw predictions.

    3. postprocess:
        Converts raw predictions into the standardized ModelOutput format.
        Examples:
        - resizing predictions back to original resolution
        - applying activation functions for visualization

    4. compute_loss:
        Computes model-specific training objectives.

    Subclasses must implement backbone().
    Other stages can be overridden when required.
    """

    def preprocess(self, batch):
        """
        Prepare input image before model inference.

        Args:
            batch (Tensor):
                Input image tensor, shaped (B,C,H,W).

        Returns:
            Tuple[Tensor, Optional[dict]]:
                - processed image tensor
                - context information required by later stages
        """
        return batch, None

    @abstractmethod
    def backbone(self, batch):
        """
        Execute the model forward computation.

        This method should return raw model outputs.
        Conversion into benchmark-compatible outputs should happen
        in postprocess().

        Args:
            batch (Tensor):
                Preprocessed input tensor.

        Returns:
            Any:
                Raw model-specific output.
        """
        ...

    def postprocess(self, logits, context):
        """
        Convert raw model output into ModelOutput.

        This method is responsible for:
            - formatting outputs
            - resizing predictions
            - generating visualization predictions

        It should not compute training losses.

        Args:
            logits:
                Raw output from backbone.

            context (Optional[dict]):
                Information returned by preprocess().

        Returns:
            ModelOutput:
                Standardized model output.
        """
        return ModelOutput(
            segmentation_logits=logits, segmentation_probabilities=torch.sigmoid(logits)
        )

    def compute_loss(
        self, model_output: ModelOutput, segmentation_target, classification_target
    ) -> LossOutput:
        """
        Compute the model's loss from predictions and targets.

        The base implementation returns an empty LossOutput. The trainer
        requires a scalar loss in both training and evaluation.

        Args:
            model_output (ModelOutput):
                Predictions produced by the model.

            segmentation_target (Tensor):
                Ground-truth segmentation mask.

            classification_target (Tensor):
                Ground-truth image-level label.

        Returns:
            LossOutput: The scalar loss and any components to log.
        """
        return LossOutput(loss=None, loss_dict={})

    def forward(self, batch) -> ModelOutput:
        """Run the model and return its predictions and loss as a pair."""
        x, context = self.preprocess(batch["image"])
        model_output = self.backbone(x)
        model_output = self.postprocess(model_output, context)

        if not isinstance(model_output, ModelOutput):
            raise TypeError("postprocess() must return a ModelOutput instance")

        loss_output = self.compute_loss(
            model_output,
            batch["mask"],
            batch["label"],
        )
        return model_output, loss_output
