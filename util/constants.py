TEST_SEED = 42
SEED = TEST_SEED  # Compatibility import for older experiment scripts.

TRAIN_SPLIT = "train"
TEST_SPLIT = "test"

EVALUATION_DEFAULT_PATH = "eval"

DROP_PARAM_KEYS = {
    "noise_map",
}

RESULT_FOLDER = (
    "results"  # "/leonardo_scratch/large/userexternal/spandol1/inpaintbench"
)

IMAGE_DEFAULT_PATH = "images"

MASK_DEFAULT_PATH = "masks"

NP_MASK_DEFAULT_PATH = "np_masks"

AUGMENTATION_DEFAULT_PATH = "augmentation"

CLASSIFICATION_DEFAULT_PATH = "classification"

CHECKPOINT_DEFAULT_PATH = "checkpoints"

TENSORBOARD_DEFAULT_PATH = "tensorboard"

CSV_LOG_DEFAULT_PATH = "logs"

LOSS_GRAPH_PATH = "loss"

LAST_CHECKPOINT_PATH = "last"
