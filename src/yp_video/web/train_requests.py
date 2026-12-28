"""The wire contract of every trainer surface, in one module.

These pydantic models are the single source of truth for train-request
parameters: defaults, bounds, enum options and field descriptions. They are
emitted as JSON schemas into ``contracts/`` (``make contract`` →
``yp_video.web.make_train_schemas``) and the frontend builds its config forms
from those schemas — so a bound or default changed here propagates to the UI
without touching TypeScript. Routers import their request model from here and
stay HTTP-thin.
"""

from __future__ import annotations

from typing import Literal, TypedDict, get_args

from pydantic import ConfigDict, Field, field_validator, model_validator

from yp_video.config import CUT_KIND_NAMES, CutKind
from yp_video.contracts.action import RECIPE_FIELDS, RECIPES
from yp_video.web.schemas import StrictModel

#: Every backbone the yp-spot registry offers, times its temporal-shift
#: variants — mirrors yp_spot/model/backbones.py (BACKBONES × plain/_tsm/_gsm);
#: tests/test_train_request_schemas.py cross-checks against the checkout.
#: Best-first per base, GSM (the recommended shift) leading each group.
FeatureArch = Literal[
    "rny008_tv_gsm", "rny008_tv_tsm", "rny008_tv",
    "rny008_gsm", "rny008_tsm", "rny008",
    "rny002_gsm", "rny002_tsm", "rny002",
    "convnexts_dv3_gsm", "convnexts_dv3_tsm", "convnexts_dv3",
    "convnextt_dv3_gsm", "convnextt_dv3_tsm", "convnextt_dv3",
    "convnextt2_gsm", "convnextt2_tsm", "convnextt2",
    "convnextt_gsm", "convnextt_tsm", "convnextt",
    "rn50_gsm", "rn50_tsm", "rn50",
    "rn18_gsm", "rn18_tsm", "rn18",
]

#: Temporal heads yp_spot/model/e2e.py supports — the same five for every
#: SPOT-based trainer (rally, action, fusion).
TemporalArch = Literal["gru", "deeper_gru", "mingru", "mstcn", "asformer"]

#: "map" keeps the epoch with the best validation mAP; "loss" the lowest loss.
Criterion = Literal["map", "loss"]


RecipeId = Literal[
    "rally",
    "rally_winner",
    "action",
    "action_actor",
    "action_rally_winner",
    "action_rally_winner_actor",
]
assert set(get_args(RecipeId)) == set(RECIPES), "RecipeId must name exactly RECIPES"

#: One of the two label families a recipe draws from; which request fields
#: apply follows from it (see ``Recipe.fields`` in the contract).
Validation = Literal["ratio", "manual", "none"]


class FusionTrainRequest(StrictModel):
    """One SPOT training run: a recipe (which heads) plus how to train it.

    A recipe-specific field (contract ``RECIPE_FIELDS``) outside the chosen
    recipe's ``fields`` is rejected: a rally run cannot carry
    ``audio_backend``, an action run ``video_limit``.
    """

    recipe: RecipeId = Field(
        default="action_rally_winner",
        description="Which task heads share the one checkpoint.",
    )
    run_name: str | None = Field(
        default=None,
        description="Run name; empty picks {date}_{views}_{recipe}_{model}.",
    )
    init_checkpoint: str | None = Field(
        default=None,
        description=(
            "Empty trains from scratch; a package carrying every head of this "
            "recipe fine-tunes from it (extra heads are skipped on load)."
        ),
    )
    camera_views: list[CutKind] = Field(
        default=list(CUT_KIND_NAMES),
        min_length=1,
        description="Cut kinds to train on: only videos whose cut is of a checked kind train or validate.",
    )

    @field_validator("camera_views")
    @classmethod
    def _canonical_views(cls, views: list[str]) -> list[str]:
        """Registry order, each once — the run name and manifest spell a
        choice one way however it was ticked."""
        return [kind for kind in CUT_KIND_NAMES if kind in views]
    validation: Validation = Field(
        default="manual",
        description=(
            "manual validates on validation_videos, the curated hold-out set; "
            "ratio holds out a seeded val_ratio of the videos; none validates "
            "on the training set (a final fit, no model selection)."
        ),
    )
    validation_videos: list[str] = Field(
        default_factory=list,
        description="manual: the videos (stems) held out as the validation set.",
    )
    val_ratio: float = Field(
        default=0.1,
        gt=0,
        lt=1,
        description="ratio: fraction of videos held out as the validation split.",
    )
    split_seed: int = Field(
        default=42,
        description="Seed for the train/val video shuffle — keep it fixed to compare runs.",
    )
    include_predictions: bool = Field(
        default=False,
        description=(
            "Action recipes: also train on videos that only have SPOT "
            "pre-annotations (no human labels). Needs manual validation so "
            "pseudo-labeled videos never validate, and partial_labels scope."
        ),
    )
    # ── Rally recipes ────────────────────────────────────────────
    video_limit: int = Field(
        default=100,
        ge=0,
        description=(
            "Rally recipes: 0 = every annotated video. A positive limit takes "
            "a seeded-shuffle subset (stable across runs) so a quick "
            "experiment doesn't extract hundreds of hours of frames first."
        ),
    )
    action_sample_fps: float = Field(
        default=30.0,
        gt=0,
        le=120,
        description="Action stream sampling rate (per-video frame stride).",
    )
    rally_sample_fps: float = Field(
        default=5.0,
        gt=0,
        le=120,
        description="Rally stream sampling rate (per-video frame stride).",
    )
    winner_sample_fps: float = Field(
        default=5.0,
        gt=0,
        le=120,
        description="Winner stream sampling rate (per-video frame stride).",
    )
    rally_clip_len: int | None = Field(
        default=None,
        ge=8,
        le=256,
        description=(
            "Mixed recipe: frames per rally clip; empty = Clip len. At 5 fps, "
            "128 frames span 25.6 s of play."
        ),
    )
    winner_clip_len: int | None = Field(
        default=None,
        ge=8,
        le=256,
        description="Mixed recipe: frames per winner clip; empty = Clip len.",
    )
    # ── Action recipes ───────────────────────────────────────────
    acc_grad_iter: int = Field(
        default=1,
        ge=1,
        le=64,
        description=(
            "Split each optimizer step into N micro-batches (batch_size must "
            "divide evenly)."
        ),
    )
    audio_backend: Literal["logmel", "atst_logmel", "none"] = Field(
        default="logmel",
        description=(
            "Action recipes: logmel adds late-fusion audio (precomputed before "
            "training); atst_logmel adds the pretrained ATST-Frame encoder's "
            "40 ms embedding to it (GPU precompute, ~3 GB per 60 videos); none "
            "trains a pure-visual model. Must match at inference. Rally recipes "
            "are always visual-only."
        ),
    )
    # ── Common ───────────────────────────────────────────────────
    feature_arch: FeatureArch = Field(
        default="rny008_tv_gsm", description="Visual backbone."
    )
    temporal_arch: TemporalArch = Field(
        default="gru", description="Temporal head over the frame features."
    )
    clip_len: int = Field(
        default=64, ge=8, le=256, description="Frames per training clip."
    )
    activation_checkpointing: bool = Field(
        default=False,
        description=(
            "Recompute the backbone's activations in the backward pass instead "
            "of keeping them: slower steps, far less GPU memory (128-frame "
            "clips at 448 need it on a 24 GB card)."
        ),
    )
    freeze_backbone: bool = Field(
        default=False,
        description=(
            "Train the heads, temporal models and audio encoder only; the "
            "backbone keeps the init checkpoint's weights. Needs an init "
            "checkpoint; no activation checkpointing."
        ),
    )
    batch_size: int = Field(default=8, ge=1, le=64)
    num_epochs: int = Field(default=50, ge=1, le=1000)
    warm_up_epochs: int = Field(
        default=3, ge=0, le=100, description="Linear LR warm-up epochs."
    )
    learning_rate: float = Field(default=0.00003, gt=0)
    location_stride: Literal[8, 16] | None = Field(
        default=None,
        description=(
            "Backbone stride of the feature map the location head scores; "
            "empty = the final (stride-32) map. A finer map gives the "
            "contact-point heatmap more cells per player."
        ),
    )
    separate_ball_labels: bool = Field(
        default=False,
        description=(
            "Train ground, antenna and net as classes of their own (all nine "
            "annotated labels). Off = the shipped six: ground and antenna "
            "train as score, net is left out."
        ),
    )
    action_learning_rate: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Optional Action head learning rate override for mixed training. "
            "The shared backbone and other heads keep learning_rate."
        ),
    )
    rally_learning_rate: float | None = Field(
        default=None, gt=0,
        description="Optional Rally head learning rate override for mixed training.",
    )
    winner_learning_rate: float | None = Field(
        default=None, gt=0,
        description="Optional Winner head learning rate override for mixed training.",
    )
    audio_learning_rate: float | None = Field(
        default=None, gt=0,
        description=(
            "Optional audio encoder learning rate; empty = Learning rate. A new "
            "audio branch on a fine-tuned checkpoint (atst_logmel from a logmel "
            "model) needs far more than a fine-tuning rate."
        ),
    )
    #: Relative share of the shared epoch frame budget per stream (integer;
    #: 2/1/1 gives the action stream half of every epoch). 1 each = even split.
    action_stream_weight: int = Field(default=1, ge=1, le=9)
    rally_stream_weight: int = Field(default=1, ge=1, le=9)
    winner_stream_weight: int = Field(default=1, ge=1, le=9)
    actor_stream_weight: int = Field(default=1, ge=1, le=9)
    action_fg_upsample: float | None = Field(
        default=None,
        gt=0,
        lt=1,
        description=(
            "Optional Action foreground sampling threshold for mixed training. "
            "At 0.5, half of Action clips are anchored on an annotated event."
        ),
    )
    action_block_upsample: float | None = Field(
        default=None,
        gt=0,
        lt=1,
        description=(
            "Mixed recipes: share of Action training clips anchored on a block "
            "event, the rarest touch. Empty samples blocks at their natural rate."
        ),
    )
    action_dilate_len: int = Field(
        default=0,
        ge=0,
        le=32,
        description=(
            "Action recipes: mark the N sampled frames on either side of each "
            "annotated touch as positive too. 0 = only the annotated frame."
        ),
    )
    num_workers: int = Field(
        default=8,
        ge=0,
        le=32,
        description="Actual training DataLoader worker processes; validation uses at most 4.",
    )
    criterion: Criterion = Field(
        default="map", description="Which epoch counts as best: top validation mAP or lowest loss."
    )
    start_val_epoch: int = Field(
        default=0,
        ge=0,
        description=(
            "Skip full metric evaluation before this zero-based epoch; "
            "validation loss is still computed every epoch."
        ),
    )
    epoch_num_frames: int | None = Field(
        default=None,
        ge=1,
        description="Frames sampled per epoch; empty uses the trainer's default budget.",
    )
    gpu: int = Field(default=0, ge=0, le=7, description="CUDA device index.")

    @model_validator(mode="after")
    def _consistent(self) -> "FusionTrainRequest":
        stray = (self.model_fields_set & RECIPE_FIELDS) - set(RECIPES[self.recipe].fields)
        if stray:
            raise ValueError(
                f"not used by the {self.recipe} recipe: {', '.join(sorted(stray))}"
            )
        if self.validation == "manual" and not self.validation_videos:
            raise ValueError("manual validation needs at least one validation video")
        if self.include_predictions and self.validation != "manual":
            raise ValueError(
                "include_predictions requires validation='manual' so "
                "validation stays human-labeled"
            )
        if self.batch_size % self.acc_grad_iter:
            raise ValueError(
                f"batch_size ({self.batch_size}) must be divisible by "
                f"acc_grad_iter ({self.acc_grad_iter})"
            )
        return self


#: A recipe's form defaults (contract ``Recipe.defaults``): any subset of the
#: request's fields, typed as the request types them.
FusionTrainDefaults = TypedDict(
    "FusionTrainDefaults",
    {name: field.annotation for name, field in FusionTrainRequest.model_fields.items()},
    total=False,
)
FusionTrainDefaults.__pydantic_config__ = ConfigDict(extra="forbid")


class ReidExportRequest(StrictModel):
    name: str | None = Field(
        default=None, description="Dataset name; empty picks a timestamped one."
    )
    split_mode: Literal["auto", "session", "crops", "all_train"] = Field(
        default="auto",
        description=(
            "How labeled events split into train/test: auto picks per corpus "
            "size, session holds out whole sessions, crops splits within "
            "sessions, all_train keeps everything for training."
        ),
    )
    test_ratio: float = Field(
        default=0.25,
        gt=0,
        lt=1,
        description="Fraction of identities/crops held out as the test split.",
    )
    seed: int = Field(default=42, description="Seed for the split shuffle.")
    masked: bool = Field(
        default=False,
        description="Reference the background-suppressed crops the masked embedders saw.",
    )
    overwrite: bool = Field(
        default=False, description="Replace an existing dataset of the same name."
    )


class ReidTrainRequest(StrictModel):
    dataset: str = Field(description="Exported dataset under reid/datasets to train on.")
    run_name: str | None = Field(
        default=None, description="Run name; empty picks a timestamped one."
    )
    epochs: int = Field(default=4, ge=1)
    batch_size: int = Field(default=16, ge=2)
    lr: float = Field(default=4e-5, gt=0)
    init_checkpoint: str | None = Field(
        default=None,
        description="Checkpoint package ref to fine-tune from (reid/checkpoints/<run>).",
    )
    overwrite: bool = Field(
        default=False, description="Replace an existing run of the same name."
    )
