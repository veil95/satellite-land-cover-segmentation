"""Train U-Net or apply a saved model to a satellite photograph."""

import argparse
import os
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from dataset import image_mask_pairs, read_image, read_mask, read_palette

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = Path("artifacts/unet_best.keras")
LEGACY_MODEL = PROJECT_ROOT / "unet_best.h5"


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def palette_path(model_path: Path) -> Path:
    return model_path.with_suffix(".classes.csv")


def training_pairs(dataset: Path, seed: int, limit: int | None):
    train = image_mask_pairs(dataset / "train")
    random.Random(seed).shuffle(train)
    if limit is not None:
        train = train[:limit]

    valid_folder = dataset / "valid"
    if valid_folder.is_dir():
        valid = image_mask_pairs(valid_folder, allow_unlabeled=True)
        if valid:
            return train, valid

    if len(train) < 2:
        raise ValueError("At least two labeled images are required for a train/validation split")
    num_valid = max(1, len(train) // 5)
    return train[num_valid:], train[:num_valid]


def make_batches(pairs, palette, size, batch_size, *, seed=None):
    import tensorflow as tf

    def read_pair(image_path, mask_path):
        image, _ = read_image(Path(os.fsdecode(image_path)), (size, size))
        mask = read_mask(Path(os.fsdecode(mask_path)), (size, size), palette)
        return image, mask

    def load_pair(image_path, mask_path):
        image, mask = tf.numpy_function(
            read_pair, [image_path, mask_path], [tf.float32, tf.int32]
        )
        image.set_shape((size, size, 3))
        mask.set_shape((size, size))
        return image, mask

    images, masks = zip(*((str(image), str(mask)) for image, mask in pairs))
    batches = tf.data.Dataset.from_tensor_slices((list(images), list(masks)))
    if seed is not None:
        batches = batches.shuffle(len(pairs), seed=seed)
    return batches.map(load_pair, num_parallel_calls=2).batch(batch_size).prefetch(1)


def train(args):
    if args.size % 8:
        raise ValueError("--size must be divisible by 8")
    if args.output.suffix != ".keras":
        raise ValueError("--output must end in .keras")
    if args.output.exists():
        raise FileExistsError(f"Checkpoint already exists: {args.output}")

    classes = args.dataset / "class_dict.csv"
    palette = read_palette(classes)
    train_pairs, valid_pairs = training_pairs(args.dataset, args.seed, args.limit)

    import tensorflow as tf

    from model import build_unet

    tf.keras.utils.set_random_seed(args.seed)
    train_batches = make_batches(train_pairs, palette, args.size, args.batch_size, seed=args.seed)
    valid_batches = make_batches(valid_pairs, palette, args.size, args.batch_size)
    unet = build_unet(args.size, len(palette))
    unet.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[
            tf.keras.metrics.SparseCategoricalAccuracy(name="pixel_accuracy"),
            tf.keras.metrics.MeanIoU(
                num_classes=len(palette), sparse_y_pred=False, name="mean_iou"
            ),
        ],
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(classes, palette_path(args.output))
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        args.output, monitor="val_loss", save_best_only=True, verbose=1
    )
    print(f"Training images: {len(train_pairs)}. Validation images: {len(valid_pairs)}.")
    unet.fit(
        train_batches,
        validation_data=valid_batches,
        epochs=args.epochs,
        callbacks=[checkpoint],
        shuffle=False,
    )
    if not args.output.is_file():
        raise RuntimeError("Training ended without a checkpoint. Check the validation loss.")


def predict(args):
    model_path = args.model
    if model_path is None:
        model_path = DEFAULT_MODEL
        if not model_path.is_file() and LEGACY_MODEL.is_file():
            model_path = LEGACY_MODEL
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")

    classes = args.classes or palette_path(model_path)
    if args.classes is None and not classes.is_file() and model_path.name == "unet_best.h5":
        classes = PROJECT_ROOT / "class_dict.csv"
    palette = read_palette(classes)
    if args.output.suffix.lower() != ".png":
        raise ValueError("--output must end in .png to preserve the palette")
    if args.output.resolve() in (args.image.resolve(), model_path.resolve(), classes.resolve()):
        raise ValueError("--output must be a separate file")

    import tensorflow as tf

    unet = tf.keras.models.load_model(model_path, compile=False)
    _, height, width, channels = unet.input_shape
    if height is None or width is None or channels != 3:
        raise ValueError("Expected a model with fixed-size RGB input")
    if unet.output_shape[-1] != len(palette):
        raise ValueError("The number of model outputs does not match the class palette")

    image, original_size = read_image(args.image, (width, height))
    inputs = tf.nest.pack_sequence_as(unet.input, [image[np.newaxis, ...]])
    scores = tf.nest.flatten(unet(inputs, training=False))[0]
    labels = np.argmax(scores[0], axis=-1)
    rgb_mask = np.array(list(palette.values()), dtype=np.uint8)[labels]
    mask = Image.fromarray(rgb_mask).resize(original_size, Image.Resampling.NEAREST)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mask.save(args.output)
    print(f"Saved mask: {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="train and validate U-Net")
    train_parser.add_argument("--dataset", type=Path, required=True)
    train_parser.add_argument("--output", type=Path, default=DEFAULT_MODEL)
    train_parser.add_argument("--size", type=positive_int, default=512)
    train_parser.add_argument("--batch-size", type=positive_int, default=2)
    train_parser.add_argument("--epochs", type=positive_int, default=10)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--limit", type=positive_int, help="limit labeled training images")
    train_parser.set_defaults(run=train)

    predict_parser = commands.add_parser("predict", help="save a color segmentation mask as PNG")
    predict_parser.add_argument("image", type=Path)
    predict_parser.add_argument(
        "--model", type=Path,
        help="model checkpoint (default: artifacts/unet_best.keras, then local unet_best.h5)",
    )
    predict_parser.add_argument("--classes", type=Path, help="override the model's class palette")
    predict_parser.add_argument("--output", type=Path, default=Path("artifacts/prediction.png"))
    predict_parser.set_defaults(run=predict)

    args = parser.parse_args()
    try:
        args.run(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
