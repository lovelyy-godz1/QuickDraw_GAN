import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_generator(latent_dim=64):
    #z -> 7x7 -> 14x14 -> 28x28, final pixels in [0,1]
    return keras.Sequential([
        layers.Input(shape=(latent_dim,)),
        layers.Dense(7 * 7 * 128, use_bias=False),
        layers.BatchNormalization(),
        layers.LeakyReLU(negative_slope=0.2),
        layers.Reshape((7, 7, 128)),
        layers.Conv2DTranspose(64, 4, strides=2, padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.LeakyReLU(negative_slope=0.2),
        layers.Conv2DTranspose(32, 4, strides=2, padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.LeakyReLU(negative_slope=0.2),
        layers.Conv2D(1, 3, padding='same', activation='sigmoid'),
    ], name='generator')


def build_discriminator():
    #28x28 image -> one logit, not a sigmoid probability
    return keras.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, 4, strides=2, padding='same'),
        layers.LeakyReLU(negative_slope=0.2),
        layers.Dropout(0.25),
        layers.Conv2D(64, 4, strides=2, padding='same'),
        layers.LeakyReLU(negative_slope=0.2),
        layers.Dropout(0.25),
        layers.Flatten(),
        layers.Dense(1),
    ], name='discriminator')


class GAN(keras.Model):
    def __init__(self, generator, discriminator, latent_dim):
        super().__init__(name='gan')
        self.generator = generator
        self.discriminator = discriminator
        self.latent_dim = latent_dim
        self.bce = keras.losses.BinaryCrossentropy(from_logits=True)
        self.d_tracker = keras.metrics.Mean(name='d_loss')
        self.g_tracker = keras.metrics.Mean(name='g_loss')
        self.real_tracker = keras.metrics.Mean(name='real_score')
        self.fake_tracker = keras.metrics.Mean(name='fake_score')

    @property
    def metrics(self):
        return [self.d_tracker, self.g_tracker, self.real_tracker, self.fake_tracker]

    def compile(self, g_optimizer, d_optimizer, **kwargs):
        super().compile(**kwargs)
        self.g_optimizer = g_optimizer
        self.d_optimizer = d_optimizer

    def train_step(self, data):
        real_images = data[0] if isinstance(data, (tuple, list)) else data
        batch_size = tf.shape(real_images)[0]

        # First step only discriminator parameters are updated.
        z = tf.random.normal((batch_size, self.latent_dim))
        fake_images = tf.stop_gradient(self.generator(z, training=False))
        with tf.GradientTape() as tape:
            real_logits = self.discriminator(real_images, training=True)
            fake_logits = self.discriminator(fake_images, training=True)
            d_loss = self.bce(tf.ones_like(real_logits), real_logits) + self.bce(
                tf.zeros_like(fake_logits), fake_logits)
        d_grads = tape.gradient(d_loss, self.discriminator.trainable_weights)
        self.d_optimizer.apply_gradients(zip(d_grads, self.discriminator.trainable_weights))

        # Second step backpropagate through D, update only generator parameters.
        z = tf.random.normal((batch_size, self.latent_dim))
        with tf.GradientTape() as tape:
            generated = self.generator(z, training=True)
            generated_logits = self.discriminator(generated, training=False)
            g_loss = self.bce(tf.ones_like(generated_logits), generated_logits)
        g_grads = tape.gradient(g_loss, self.generator.trainable_weights)
        self.g_optimizer.apply_gradients(zip(g_grads, self.generator.trainable_weights))

        self.d_tracker.update_state(d_loss)
        self.g_tracker.update_state(g_loss)
        self.real_tracker.update_state(tf.reduce_mean(tf.sigmoid(real_logits)))
        self.fake_tracker.update_state(tf.reduce_mean(tf.sigmoid(fake_logits)))
        return {metric.name: metric.result() for metric in self.metrics}
