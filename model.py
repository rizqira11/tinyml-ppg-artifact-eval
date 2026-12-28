"""Dual-head 1D-CNN: input (1280, 2) -> mechanism (12) + severity (4).

Uses only TensorFlow Lite Micro INT8-supported operators (Conv2D via Conv1D,
MaxPool2D, Mean, FullyConnected, Softmax, Reshape, ExpandDims, Squeeze).
"""
import tensorflow as tf
from tensorflow.keras import layers


def _block(x, filters, kernel, stride=1):
    x = layers.Conv1D(filters, kernel, strides=stride, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    return layers.ReLU()(x)


def build_model(cfg):
    inp = layers.Input(shape=(cfg["input_length"], cfg["input_channels"]), name="signal")
    x = _block(inp, 16, 9, stride=2)          # 640
    x = layers.MaxPooling1D(2)(x)             # 320
    x = _block(x, 32, 7)
    x = layers.MaxPooling1D(2)(x)             # 160
    x = _block(x, 48, 5)
    x = layers.MaxPooling1D(2)(x)             # 80
    x = _block(x, 64, 3)
    x = layers.GlobalAveragePooling1D()(x)
    shared = layers.Dense(64, activation="relu")(x)
    shared = layers.Dropout(0.3)(shared)

    mech = layers.Dense(cfg["n_mechanism"], activation="softmax", name="mechanism")(shared)
    sev = layers.Dense(cfg["n_severity"], activation="softmax", name="severity")(shared)
    return tf.keras.Model(inp, [mech, sev], name="dual_head_cnn")
