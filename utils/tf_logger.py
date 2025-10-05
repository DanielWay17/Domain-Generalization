import tensorflow as tf
import numpy as np
from io import BytesIO
from PIL import Image


class TFLogger(object):
    def __init__(self, log_dir):
        """Create a summary writer logging to log_dir."""
        self.writer = tf.summary.create_file_writer(log_dir)

    def scalar_summary(self, tag, value, step):
        """Log a scalar variable."""
        with self.writer.as_default():
            tf.summary.scalar(tag, value, step=step)
            self.writer.flush()

    def image_summary(self, tag, images, step):
        """Log a list of images."""
        if not isinstance(images, list):
            images = [images]

        # Convert to tensor (float32, normalized)
        imgs = []
        for img in images:
            if isinstance(img, np.ndarray):
                if img.dtype != np.float32:
                    img = img.astype(np.float32)
                # normalize to [0,1] if needed
                if img.max() > 1.0:
                    img = img / 255.0
            imgs.append(img)

        imgs_tensor = tf.convert_to_tensor(np.stack(imgs, axis=0))
        with self.writer.as_default():
            tf.summary.image(tag, imgs_tensor, step=step)
            self.writer.flush()

    def histo_summary(self, tag, values, step, bins=1000):
        """Log a histogram of the tensor of values."""
        values = np.array(values)
        with self.writer.as_default():
            tf.summary.histogram(tag, values, step=step)
            self.writer.flush()
