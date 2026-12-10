"""
TensorFlow/Keras model architectures matching Eksperimen_CBIR_Batik_Nitik_(1).ipynb
and Laporan_Final_Project.docx (Bab 3.4 & Bab 4.1).

Models:
  - M1: Custom Multi-Layer CNN + GAP (256-D)
  - M2: Transfer Learning MobileNetV2 + CBAM (512-D)
  - M3: Hybrid Multi-Scale Feature Fusion ResNet50-CBAM (1024-D)
"""
from __future__ import annotations

try:
    import tensorflow as tf  # type: ignore[import-not-found]
    from tensorflow import keras  # type: ignore[import-not-found]
    from tensorflow.keras import layers  # type: ignore[import-not-found]

    TF_AVAILABLE = True
except ImportError:
    tf = None
    keras = None
    layers = None
    TF_AVAILABLE = False

from ..config import IMG_SIZE, N_CLASSES


if TF_AVAILABLE and tf is not None and keras is not None and layers is not None:

    class ChannelMean(layers.Layer):
        def call(self, x):
            return tf.reduce_mean(x, axis=-1, keepdims=True)

    class ChannelMax(layers.Layer):
        def call(self, x):
            return tf.reduce_max(x, axis=-1, keepdims=True)

    class ResNetPreprocess(layers.Layer):
        """[0, 1] RGB -> Caffe BGR minus ImageNet channel means for ResNet50."""

        def call(self, x):
            x = x[..., ::-1] * 255.0
            return x - tf.constant([103.939, 116.779, 123.68])

    def cbam(x, ratio: int = 16, name: str = "cbam"):
        """Convolutional Block Attention Module (Woo et al., 2018)."""
        ch = x.shape[-1]
        mlp1 = layers.Dense(max(ch // ratio, 8), activation="relu", name=f"{name}_mlp1")
        mlp2 = layers.Dense(ch, name=f"{name}_mlp2")
        avg = layers.GlobalAveragePooling2D(keepdims=True)(x)
        mx = layers.GlobalMaxPooling2D(keepdims=True)(x)
        ca = layers.Activation("sigmoid", name=f"{name}_channel")(
            layers.Add()([mlp2(mlp1(avg)), mlp2(mlp1(mx))])
        )
        x = layers.Multiply()([x, ca])  # F' = Mc(F) * F
        sp = layers.Concatenate()([ChannelMean()(x), ChannelMax()(x)])
        sa = layers.Conv2D(
            1, 7, padding="same", activation="sigmoid", name=f"{name}_spatial"
        )(sp)
        return layers.Multiply()([x, sa])  # F'' = Ms(F') * F'

    def build_model(
        mkey: str,
        weights: str | None = None,
        n_classes: int = N_CLASSES,
        bn_momentum_m1: float = 0.5,
    ):
        """Build classification model + return (full_model, backbone)."""
        inp = keras.Input((IMG_SIZE, IMG_SIZE, 3))
        base = None

        if mkey == "M1":
            x = inp
            for f in [32, 64, 128, 256]:
                x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
                x = layers.BatchNormalization(momentum=bn_momentum_m1)(x)
                x = layers.ReLU()(x)
                x = layers.MaxPooling2D(2)(x)
            x = layers.GlobalAveragePooling2D()(x)
            emb = layers.Dense(256, name="embedding")(x)
            h = layers.Dropout(0.3)(emb)

        elif mkey == "M2":
            base = keras.applications.MobileNetV2(
                include_top=False, weights=weights, input_shape=(IMG_SIZE, IMG_SIZE, 3)
            )
            x = layers.Rescaling(2.0, offset=-1.0)(inp)
            x = base(x, training=False)  # 7x7x1280
            x = layers.GlobalAveragePooling2D()(cbam(x, name="cbam"))
            x = layers.Dense(512)(x)
            emb = layers.BatchNormalization(name="embedding")(x)
            h = layers.Dropout(0.3)(emb)

        elif mkey == "M3":
            rn = keras.applications.ResNet50(
                include_top=False, weights=weights, input_shape=(IMG_SIZE, IMG_SIZE, 3)
            )
            base = keras.Model(
                rn.input,
                [
                    rn.get_layer("conv4_block6_out").output,
                    rn.get_layer("conv5_block3_out").output,
                ],
                name="resnet50_multiskala",
            )
            c4, c5 = base(ResNetPreprocess()(inp), training=False)
            f4 = layers.GlobalAveragePooling2D()(cbam(c4, name="cbam_c4"))
            f5 = layers.GlobalAveragePooling2D()(cbam(c5, name="cbam_c5"))
            x = layers.Concatenate()([f4, f5])  # 3072-D
            x = layers.Dense(1024)(x)
            x = layers.BatchNormalization()(x)
            emb = layers.ReLU(name="embedding")(x)
            h = layers.Dropout(0.4)(emb)

        else:
            raise ValueError(f"Unknown model key: {mkey}")

        out = layers.Dense(n_classes, activation="softmax", name="softmax")(h)
        return keras.Model(inp, out, name=mkey), base

    def load_embedding_extractor(mkey: str, weights_path: str):
        """Load trained .weights.h5 and return the L2-ready embedding extractor."""
        model, _ = build_model(mkey, weights=None)
        model.load_weights(weights_path)
        return keras.Model(model.input, model.get_layer("embedding").output)
else:

    def build_model(*args, **kwargs):
        raise RuntimeError(
            "TensorFlow belum terpasang di environment ini. Install tensorflow untuk memuat bobot model."
        )

    def load_embedding_extractor(*args, **kwargs):
        raise RuntimeError(
            "TensorFlow belum terpasang di environment ini. Install tensorflow untuk memuat bobot model."
        )
