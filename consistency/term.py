import torch.nn.functional as F
from consistency.loss import reversal_permutation, consistency_loss
from consistency.memory import PredictionMemory


class ConsistencyTerm:
    """Computes the weighted consistency loss for a batch, updates the memory,
    and tracks the running average inconsistency (the number to report)."""

    def __init__(self, label_order, lam=0.1, warmup_steps=100, log_every=100):
        # Store the labels in the order used by the model.
        self.label_order = list(label_order)

        # Create the permutation of labels that handles reversed relationships.
        self.perm = reversal_permutation(self.label_order)

        # Create a memory bank to store predictions for each data instance.
        # The memory has one column per label.
        self.memory = PredictionMemory(len(self.label_order))

        # Set the weight of the consistency loss.
        # A higher lambda means consistency loss has more influence.
        self.lam = lam

        # Set how many training steps it takes for the consistency loss to reach its full weight.
        self.warmup_steps = warmup_steps

        # Set how often we print the consistency statistics.
        self.log_every = log_every

        # Keep track of how many batches/steps have been processed.
        self.step = 0

        # Store the accumulated consistency loss for logging.
        self._sum = 0.0

        # Store the total number of valid partner pairs for logging.
        self._pairs = 0.0


    def __call__(self, logits, instance_idx, partner_idx):
        self.step += 1

        # Look up the stored predictions for the partner instances.
        probs, has = self.memory.lookup(partner_idx)

        # Move the retrieved probabilities and mask to the same device
        probs, has = probs.to(logits.device), has.to(logits.device)

        # Calculate the consistency loss for the current batch.
        term = consistency_loss(logits, probs, self.perm.to(logits.device), has)

        # Store the current batch's predictions in memory.
        # softmax converts the raw logits into probabilities.
        self.memory.update(instance_idx, F.softmax(logits.detach(), dim=-1))

        # Count how many valid partner predictions were found in memory.
        n = float(has.sum().item())

        # Add this batch's loss to the running total used for logging.
        self._sum += float(term.item()) * n

        # Add the number of valid pairs to the running pair count.
        self._pairs += n

        # If logging is enabled and we have reached the logging interval,
        if self.log_every and self.step % self.log_every == 0:
            print(f"[consistency] step {self.step}: mean KL over "
                  f"{int(self._pairs)} pairs = {self._sum / max(self._pairs, 1):.4f}")

            # Reset the logging totals so the next interval
            # starts counting from zero.
            self._sum, self._pairs = 0.0, 0.0

        # Gradually increase the consistency loss weight during training.
        # At first, the weight is small; it grows until it reaches lambda.
        weight = self.lam * min(1.0, self.step / max(1, self.warmup_steps))

        # Return the consistency loss multiplied by its current weight.
        # This is the value that can be added to the main training loss.
        return weight * term * n
