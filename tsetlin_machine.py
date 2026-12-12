"""
Approach 1: Tsetlin Machine (Optimized)
Based on: Granmo, "The Tsetlin Machine" (2018) + CAIR fast implementation.

Core idea: Each "clause" is a conjunction (AND) of binary literals.
Training uses Tsetlin Automata (finite state machines) — no gradients.

Key operations: AND of literals, clause voting (integer sums), automata updates (inc/dec).

This version is optimized for numpy with vectorized operations where possible.
"""
import numpy as np
import time


class TsetlinMachine:
    def __init__(self, n_features, n_clauses=50, n_classes=10,
                 threshold=15, s=3.9, n_states=100):
        self.name = "Tsetlin Machine"
        self.n_features = n_features
        self.n_literals = 2 * n_features  # original + negated
        self.n_clauses = n_clauses
        self.n_classes = n_classes
        self.T = threshold
        self.s = s
        self.n_states = n_states

        # Tsetlin Automata states: shape (n_classes, n_clauses, n_literals)
        # States 1..n_states → exclude; n_states+1..2*n_states → include
        self.ta_state = np.full(
            (n_classes, n_clauses, self.n_literals),
            n_states, dtype=np.int16
        )

    def _get_actions(self):
        """Include actions: 1 if state > n_states."""
        return (self.ta_state > self.n_states).astype(np.uint8)

    def _prepare_literals(self, X_bin):
        """[x1..xn, NOT x1..NOT xn]"""
        return np.hstack([X_bin, 1 - X_bin])

    def _evaluate_clauses(self, X_literals):
        """
        Vectorized clause evaluation.
        A clause outputs 1 iff ALL included literals are 1.
        """
        actions = self._get_actions()
        n_samples = X_literals.shape[0]
        clause_outputs = np.ones(
            (n_samples, self.n_classes, self.n_clauses), dtype=np.int32
        )

        for c in range(self.n_classes):
            for j in range(self.n_clauses):
                included = np.where(actions[c, j] == 1)[0]
                if len(included) == 0:
                    continue
                # Vectorized: all samples at once
                clause_outputs[:, c, j] = np.all(
                    X_literals[:, included] == 1, axis=1
                ).astype(np.int32)

        return clause_outputs

    def _compute_class_sums(self, clause_outputs):
        """Positive clauses (even) vote +1, negative clauses (odd) vote -1."""
        pos = clause_outputs[:, :, 0::2].sum(axis=2)
        neg = clause_outputs[:, :, 1::2].sum(axis=2)
        return np.clip(pos - neg, -self.T, self.T)

    def predict(self, X_bin):
        X_lit = self._prepare_literals(X_bin)
        clause_out = self._evaluate_clauses(X_lit)
        class_sums = self._compute_class_sums(clause_out)
        return np.argmax(class_sums, axis=1)

    def _update_sample(self, x_lit, target, actions, clause_out):
        """Update automata for one sample. Vectorized over clauses and literals."""
        for c in range(self.n_classes):
            # Compute class sum for this class
            pos = clause_out[c, 0::2].sum()
            neg = clause_out[c, 1::2].sum()
            class_sum = int(np.clip(pos - neg, -self.T, self.T))

            if c == target:
                # TYPE I FEEDBACK
                for j in range(self.n_clauses):
                    is_pos = (j % 2 == 0)
                    if is_pos:
                        prob = (self.T - class_sum) / (2.0 * self.T)
                    else:
                        prob = (self.T + class_sum) / (2.0 * self.T)

                    if np.random.random() > prob:
                        continue

                    if clause_out[c, j] == 1:
                        # Reinforce: push matching→include, non-matching→exclude
                        mask_match = (x_lit == 1)
                        # Reward matching: increment with prob (s-1)/s
                        reward_mask = mask_match & (np.random.random(self.n_literals) <= (self.s - 1) / self.s)
                        self.ta_state[c, j, reward_mask] = np.minimum(
                            self.ta_state[c, j, reward_mask] + 1,
                            2 * self.n_states
                        )
                        # Penalize non-matching: decrement with prob 1/s
                        penalty_mask = ~mask_match & (np.random.random(self.n_literals) <= 1.0 / self.s)
                        self.ta_state[c, j, penalty_mask] = np.maximum(
                            self.ta_state[c, j, penalty_mask] - 1, 1
                        )
                    else:
                        # Clause didn't fire: push all toward exclude with prob 1/s
                        decay_mask = np.random.random(self.n_literals) <= 1.0 / self.s
                        self.ta_state[c, j, decay_mask] = np.maximum(
                            self.ta_state[c, j, decay_mask] - 1, 1
                        )
            else:
                # TYPE II FEEDBACK: break clauses that fire for wrong class
                for j in range(self.n_clauses):
                    is_pos = (j % 2 == 0)
                    if is_pos:
                        prob = (self.T + class_sum) / (2.0 * self.T)
                    else:
                        prob = (self.T - class_sum) / (2.0 * self.T)

                    if np.random.random() > prob:
                        continue

                    if clause_out[c, j] == 1:
                        # Push excluded zero-literals toward include to break clause
                        excluded = (actions[c, j] == 0)
                        zero_lit = (x_lit == 0)
                        candidates = excluded & zero_lit
                        if candidates.any():
                            flip_idx = np.where(candidates)[0]
                            chosen = np.random.choice(flip_idx)
                            self.ta_state[c, j, chosen] = min(
                                self.ta_state[c, j, chosen] + 1,
                                2 * self.n_states
                            )

    def train(self, X_train, y_train, epochs=10, batch_size=1):
        n = X_train.shape[0]
        history = []
        X_lit_all = self._prepare_literals(X_train)

        for epoch in range(epochs):
            t0 = time.time()
            indices = np.random.permutation(n)
            n_train = min(n, 5000)

            for i in range(n_train):
                idx = indices[i]
                x_lit = X_lit_all[idx]
                actions = self._get_actions()

                # Evaluate clauses for this single sample
                clause_out = np.ones((self.n_classes, self.n_clauses), dtype=np.int32)
                for c in range(self.n_classes):
                    for j in range(self.n_clauses):
                        included = np.where(actions[c, j] == 1)[0]
                        if len(included) > 0:
                            clause_out[c, j] = int(np.all(x_lit[included] == 1))

                self._update_sample(x_lit, y_train[idx], actions, clause_out)

            elapsed = time.time() - t0
            eval_idx = np.random.choice(n, min(2000, n), replace=False)
            acc = (self.predict(X_train[eval_idx]) == y_train[eval_idx]).mean()
            history.append(acc)
            print(f"  Epoch {epoch+1}/{epochs}: train_acc={acc:.4f} time={elapsed:.1f}s")

        return history

    def memory_bytes(self):
        return self.ta_state.nbytes
