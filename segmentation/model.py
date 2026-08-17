
import tensorflow as tf

from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    Conv2DTranspose,
    concatenate
)

from tensorflow.keras.models import Model


# ==================================================
# Convolution Block
# ==================================================

def conv_block(x, filters):

    x = Conv2D(
        filters,
        3,
        activation="relu",
        padding="same"
    )(x)

    x = Conv2D(
        filters,
        3,
        activation="relu",
        padding="same"
    )(x)

    return x


# ==================================================
# Encoder Block
# ==================================================

def encoder_block(x, filters):

    c = conv_block(x, filters)

    p = MaxPooling2D(
        (2, 2)
    )(c)

    return c, p


# ==================================================
# Decoder Block
# ==================================================

def decoder_block(x, skip, filters):

    x = Conv2DTranspose(
        filters,
        2,
        strides=2,
        padding="same"
    )(x)

    x = concatenate(
        [x, skip]
    )

    x = conv_block(
        x,
        filters
    )

    return x


# ==================================================
# Dice Coefficient
# ==================================================

def dice_coefficient(y_true, y_pred):

    smooth = 1e-6

    y_true = tf.cast(
        y_true,
        tf.float32
    )

    y_pred = tf.cast(
        y_pred,
        tf.float32
    )

    y_true = tf.reshape(
        y_true,
        [-1]
    )

    y_pred = tf.reshape(
        y_pred,
        [-1]
    )

    intersection = tf.reduce_sum(
        y_true * y_pred
    )

    dice = (
        (2.0 * intersection + smooth)
        /
        (
            tf.reduce_sum(y_true)
            +
            tf.reduce_sum(y_pred)
            +
            smooth
        )
    )

    return dice


# ==================================================
# IoU / Jaccard Index
# ==================================================

def iou_score(y_true, y_pred):

    smooth = 1e-6

    y_true = tf.cast(
        y_true,
        tf.float32
    )

    y_pred = tf.cast(
        y_pred,
        tf.float32
    )

    y_true = tf.reshape(
        y_true,
        [-1]
    )

    y_pred = tf.reshape(
        y_pred,
        [-1]
    )

    intersection = tf.reduce_sum(
        y_true * y_pred
    )

    union = (
        tf.reduce_sum(y_true)
        +
        tf.reduce_sum(y_pred)
        -
        intersection
    )

    iou = (
        (intersection + smooth)
        /
        (union + smooth)
    )

    return iou


# ==================================================
# Build U-Net Model
# ==================================================

def build_unet(
    input_shape=(128, 128, 3)
):

    # --------------------------------------------------
    # Input
    # --------------------------------------------------

    inputs = Input(
        shape=input_shape
    )

    # --------------------------------------------------
    # Encoder
    # --------------------------------------------------

    c1, p1 = encoder_block(
        inputs,
        32
    )

    c2, p2 = encoder_block(
        p1,
        64
    )

    c3, p3 = encoder_block(
        p2,
        128
    )

    # --------------------------------------------------
    # Bottleneck
    # --------------------------------------------------

    bn = conv_block(
        p3,
        256
    )

    # --------------------------------------------------
    # Decoder
    # --------------------------------------------------

    d1 = decoder_block(
        bn,
        c3,
        128
    )

    d2 = decoder_block(
        d1,
        c2,
        64
    )

    d3 = decoder_block(
        d2,
        c1,
        32
    )

    # --------------------------------------------------
    # Binary Segmentation Output
    # --------------------------------------------------

    outputs = Conv2D(
        1,
        1,
        activation="sigmoid"
    )(d3)

    # --------------------------------------------------
    # Create Model
    # --------------------------------------------------

    model = Model(
        inputs=inputs,
        outputs=outputs
    )

    # --------------------------------------------------
    # Compile Model
    # --------------------------------------------------

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            dice_coefficient,
            iou_score
        ]
    )

    return model


# ==================================================
# Test Model
# ==================================================

if __name__ == "__main__":

    print("=" * 50)
    print("VisionGuard - U-Net Model")
    print("=" * 50)

    model = build_unet()

    model.summary()

