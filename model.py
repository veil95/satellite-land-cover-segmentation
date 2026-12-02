"""U-Net architecture for land-cover segmentation."""

from tensorflow.keras import Model, layers


def build_unet(size: int, num_classes: int) -> Model:
    inputs = layers.Input(shape=(size, size, 3))
    output = inputs
    skips = []
    for filters in (64, 128, 256):
        output = layers.Conv2D(filters, 3, activation="relu", padding="same")(output)
        output = layers.Conv2D(filters, 3, activation="relu", padding="same")(output)
        skips.append(output)
        output = layers.MaxPooling2D()(output)

    output = layers.Conv2D(512, 3, activation="relu", padding="same")(output)
    output = layers.Conv2D(512, 3, activation="relu", padding="same")(output)

    for filters, skip in zip((256, 128, 64), reversed(skips)):
        output = layers.Conv2DTranspose(filters, 2, strides=2, padding="same")(output)
        output = layers.concatenate([output, skip])
        output = layers.Conv2D(filters, 3, activation="relu", padding="same")(output)
        output = layers.Conv2D(filters, 3, activation="relu", padding="same")(output)

    outputs = layers.Conv2D(num_classes, 1, activation="softmax")(output)
    return Model(inputs=inputs, outputs=outputs)
