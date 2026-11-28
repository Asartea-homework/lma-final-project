import torch


class PredictionMemory:
    """Stores the latest predicted probabilities per instance index."""

    def __init__(self, n_labels):
        # Store how many possible labels the model predicts.
        self.n_labels = n_labels
        # Create an empty memory for storing probability predictions.
        self.probs = torch.zeros(0, n_labels)
        # Create an empty Boolean array to track which instances already have a prediction stored.
        self.seen = torch.zeros(0, dtype=torch.bool)

    def _ensure(self, size):
        # Check how many instances our memory can currently hold.
        old = self.probs.shape[0]
        if size <= old:
            return

        # Expand the memory to make room for more instances.
        new = max(size, 2 * old, 1024)
        # Create a larger probability storage tensor filled with zeros.
        probs = torch.zeros(new, self.n_labels)
        # Create a larger Boolean tensor, initially marking all entries as not having a stored prediction.
        seen = torch.zeros(new, dtype=torch.bool)
        # Copy the old probability values into the new memory.
        probs[:old] = self.probs
        # Copy the old tracking information into the new memory.
        seen[:old] = self.seen
        # Replace the old memory with the newly expanded tensors.
        self.probs, self.seen = probs, seen

    def lookup(self, partner_idx):
        # Move the partner indices to the CPU, remove gradients and convert them to integers.
        idx = partner_idx.detach().cpu().long()

        if idx.numel() == 0:
            return self.probs[:0], torch.zeros(0)

        # Make sure memory is large enough to hold the highest index.
        self._ensure(max(int(idx.max().item()) + 1, 1))

        # Replace negative indices with 0 temporarily.
        # This prevents invalid indexing when retrieving probabilities.
        safe = idx.clamp(min=0)
        probs = self.probs[safe]

        # Create a mask to identify which requested indices:
        # - are valid (not negative),
        # - have a prediction stored in memory.
        # Convert True/False values into 1.0/0.0.
        mask = ((idx >= 0) & self.seen[safe]).float()

        return probs, mask

    @torch.no_grad()
    def update(self, instance_idx, probs):
        # Move the instance indices to the CPU, remove gradients and convert them to integers.
        idx = instance_idx.detach().cpu().long()

        if idx.numel() == 0:
            return

        # Make sure memory is large enough for the highest instance index.
        self._ensure(max(int(idx.max().item()) + 1, 1))

        # Create a mask that identifies valid indices
        ok = idx >= 0
        # Store the new probabilities for the valid instances.
        self.probs[idx[ok]] = probs.detach().cpu()[ok]
        # Mark these instances as having a prediction stored.
        self.seen[idx[ok]] = True