"""Chapter 13: listing 4, from the section on pytorch and tensorflow.

Extracted from doc/BookML/chapter13.tex.
"""

import tensorflow as tf
from tensorflow.keras import layers


class Block(layers.Layer):
    """Eq. (13.14) in Keras; note key_dim is d_k, not d."""
    def __init__(self, d=64, H=4, d_ff=256, dropout=0.1):
        super().__init__()
        if H < 1 or d % H:
            raise ValueError("H must divide d")
        self.ln1 = layers.LayerNormalization(epsilon=1e-5)
        self.attn = layers.MultiHeadAttention(num_heads=H, key_dim=d // H,
                                              dropout=dropout)
        self.ln2 = layers.LayerNormalization(epsilon=1e-5)
        self.mlp = tf.keras.Sequential([
            layers.Dense(d_ff, activation="gelu"),
            layers.Dense(d), layers.Dropout(dropout)])

    def call(self, x, training=False):
        h = self.ln1(x)
        n = tf.shape(x)[1]
        keep = tf.linalg.band_part(tf.ones([n, n], tf.bool), -1, 0)
        x = x + self.attn(h, h, h, attention_mask=keep[None, :, :],
                          training=training)
        return x + self.mlp(self.ln2(x), training=training)


def build(n_vocab, n_ctx=64, d=64, H=4, d_ff=256, n_blocks=2):
    inp = layers.Input(shape=(n_ctx,), dtype="int32")
    tok = layers.Embedding(n_vocab, d)(inp)
    positions = layers.Lambda(lambda t: tf.tile(
        tf.range(n_ctx)[None, :], [tf.shape(t)[0], 1]))(inp)
    pos = layers.Embedding(n_ctx, d, name="positions")(positions)
    x = tok + pos
    for _ in range(n_blocks):
        x = Block(d, H, d_ff)(x)
    out = layers.Dense(n_vocab)(layers.LayerNormalization(epsilon=1e-5)(x))
    model = tf.keras.Model(inp, out)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(3e-4),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    return model


model = build(8, n_ctx=4, d=8, H=2, d_ff=16)
tokens = tf.constant([[1, 2, 3, 4, 5]])
x = tokens[:, :-1]
tf.debugging.assert_near(model(x)[:, :3],
                         model(tf.constant([[1, 2, 3, 7]]))[:, :3])
pos = model.get_layer("positions")
before = pos.get_weights()[0].copy()
model.train_on_batch(x, tokens[:, 1:])
assert (before != pos.get_weights()[0]).any()
