"""Chapter 16: listing 2, from the section on implementations in the libraries.

Extracted from doc/BookML/chapter16.tex.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class Sampling(layers.Layer):
    """Eq. (16.9): h = mu + sigma * eps, with fresh Gaussian noise."""
    def call(self, inputs):
        mu, logvar = inputs
        eps = tf.random.normal(tf.shape(mu))
        return mu + tf.exp(0.5 * logvar) * eps


d, d_h = 784, 16
enc_in = keras.Input(shape=(d,))
e = layers.Dense(256, activation="relu")(enc_in)
mu = layers.Dense(d_h, name="mu")(e)
logvar = layers.Dense(d_h, name="logvar")(e)         # log sigma^2, unconstrained
h = Sampling()([mu, logvar])
encoder = keras.Model(enc_in, [mu, logvar, h], name="encoder")

dec_in = keras.Input(shape=(d_h,))
dd = layers.Dense(256, activation="relu")(dec_in)
logits = layers.Dense(d)(dd)                          # Bernoulli logits
decoder = keras.Model(dec_in, logits, name="decoder")


class VAE(keras.Model):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder, self.decoder = encoder, decoder

    def train_step(self, x):
        if isinstance(x, (tuple, list)):
            x = x[0]
        with tf.GradientTape() as tape:
            mu, logvar, h = self.encoder(x)
            logits = self.decoder(h)
            rec = -tf.reduce_sum(                     # log p(x|h), Bernoulli
                tf.nn.sigmoid_cross_entropy_with_logits(labels=x, logits=logits),
                axis=1)
            kl = 0.5 * tf.reduce_sum(                 # Eq. (16.8)
                tf.square(mu) + tf.exp(logvar) - logvar - 1.0, axis=1)
            loss = -tf.reduce_mean(rec - kl)          # minimise the negative ELBO
        g = tape.gradient(loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(g, self.trainable_weights))
        return {"elbo": -loss}


vae = VAE(encoder, decoder)
vae.compile(optimizer=keras.optimizers.Adam(1e-3))
tf.random.set_seed(16)
x_train = tf.cast(tf.random.uniform((32, d)) < 0.5, tf.float32)
before = decoder.weights[0].numpy().copy()
result = vae.train_step(x_train)
tf.debugging.assert_all_finite(result["elbo"], "Invalid ELBO")
assert (decoder.weights[0].numpy() != before).any()
