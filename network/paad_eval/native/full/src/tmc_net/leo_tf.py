from __future__ import annotations

import numpy as np


class FrozenNativeTF:
    def __init__(self, model, identity, cache_enabled=False):
        import tensorflow as tf
        self.tf = tf
        self.model = model
        self.device = model.weights[0].device
        self.identity = str(identity)
        self.forward_count = 0
        self.backward_count = 0
        self.cache_enabled = bool(cache_enabled)
        self._q_cache, self._vjp_cache = {}, {}
        self.q_requests = self.vjp_requests = 0
        self.q_cache_hits = self.vjp_cache_hits = 0
        self.q_parity_checks = self.vjp_parity_checks = 0
        if model.input_shape[-1] != 28 or model.output_shape[-1] != 4:
            raise ValueError("Native LEO model must have 28 inputs and four outputs")

    def q(self, observation):
        x = np.asarray(observation, dtype=np.float32).reshape(1, 28)
        self.q_requests += 1
        key = x.tobytes()
        if self.cache_enabled and key in self._q_cache:
            self.q_cache_hits += 1
            value = self._q_cache[key]
            if self.q_cache_hits % 1000 == 0:
                self.q_parity_checks += 1
                if not np.array_equal(value, self._native_q(x)):
                    raise RuntimeError("Frozen native Q exact cache parity failed")
            return value.tolist()
        value = self._native_q(x)
        if self.cache_enabled:
            if len(self._q_cache) >= 128:
                self._q_cache.clear()
            self._q_cache[key] = value
        return value.tolist()

    def _native_q(self, x):
        self.forward_count += 1


        with self.tf.device(self.device):
            return self.model(self.tf.convert_to_tensor(x), training=False).numpy().reshape(4)

    def vjp(self, observation, output_direction):


        x = np.asarray(observation, dtype=np.float32).reshape(1, 28)
        direction = np.asarray(output_direction, dtype=np.float32).reshape(1, 4)
        self.vjp_requests += 1
        key = (x.tobytes(), direction.tobytes())
        if self.cache_enabled and key in self._vjp_cache:
            self.vjp_cache_hits += 1
            value = self._vjp_cache[key]
            if self.vjp_cache_hits % 1000 == 0:
                self.vjp_parity_checks += 1
                if not np.array_equal(value, self._native_vjp(x, direction)):
                    raise RuntimeError("Frozen native VJP exact cache parity failed")
            return value.tolist()
        value = self._native_vjp(x, direction)
        if self.cache_enabled:
            if len(self._vjp_cache) >= 128:
                self._vjp_cache.clear()
            self._vjp_cache[key] = value
        return value.tolist()

    def _native_vjp(self, observation, output_direction):
        tf = self.tf
        with tf.device(self.device):
            x = tf.convert_to_tensor(observation)
            direction = tf.convert_to_tensor(output_direction)
            with tf.GradientTape(watch_accessed_variables=False) as tape:
                tape.watch(x)
                q = self.model(x, training=False)
                loss = tf.reduce_sum(q * direction)
            grad = tape.gradient(loss, x)
        self.forward_count += 1
        self.backward_count += 1
        if grad is None:
            raise RuntimeError("Native model input VJP is disconnected")
        return grad.numpy().reshape(28)

    def cost_receipt(self):
        return {"q_requests": self.q_requests, "vjp_requests": self.vjp_requests,
                "q_cache_hits": self.q_cache_hits, "vjp_cache_hits": self.vjp_cache_hits,
                "q_parity_checks": self.q_parity_checks, "vjp_parity_checks": self.vjp_parity_checks,
                "actual_native_F": self.forward_count, "actual_native_B": self.backward_count}
