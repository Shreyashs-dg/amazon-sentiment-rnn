"""One-time export of the tuned BiGRU weights to a NumPy file, so the app can run without TensorFlow."""
import numpy as np
from tensorflow import keras

m = keras.models.load_model("artifacts/tuned_model.keras", compile=False)
emb = next(l for l in m.layers if isinstance(l, keras.layers.Embedding))
bi = next(l for l in m.layers if isinstance(l, keras.layers.Bidirectional))
dense = [l for l in m.layers if isinstance(l, keras.layers.Dense)]

# the NumPy code assumes Keras' default GRU settings, so check them
assert bi.merge_mode == "concat" and len(dense) == 2
for g in (bi.forward_layer, bi.backward_layer):
    assert g.reset_after and g.use_bias
    assert g.activation.__name__ == "tanh" and g.recurrent_activation.__name__ == "sigmoid"
assert dense[0].activation.__name__ == "relu" and dense[1].activation.__name__ == "sigmoid"

fk, fr, fb = bi.forward_layer.get_weights()
bk, br, bb = bi.backward_layer.get_weights()
np.savez_compressed(
    "artifacts/bigru_weights.npz",
    embedding=emb.get_weights()[0],
    fw_kernel=fk, fw_recurrent=fr, fw_bias=fb,
    bw_kernel=bk, bw_recurrent=br, bw_bias=bb,
    dense1_w=dense[0].get_weights()[0], dense1_b=dense[0].get_weights()[1],
    dense2_w=dense[1].get_weights()[0], dense2_b=dense[1].get_weights()[1],
)
print({k: v.shape for k, v in np.load("artifacts/bigru_weights.npz").items()})