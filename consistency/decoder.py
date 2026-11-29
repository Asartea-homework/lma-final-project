import logging

import torch

from machamp.model.classification_decoder import MachampClassificationDecoder
from consistency.term import ConsistencyTerm

logger = logging.getLogger(__name__)


class ConsistencyClassificationDecoder(MachampClassificationDecoder):
    """MaChAmp's classification decoder plus a consistency loss.

    Settings come from the task config (they arrive as keyword arguments):
      cons_lambda        weight of the consistency term (0 = off)
      cons_warmup_steps  steps over which the weight ramps up from 0
      cons_log_every     print the running mean inconsistency every N steps (0 = never)
      cons_instance_col  column of instance_idx in the TSV (default 7)
      cons_partner_col   column of partner_idx in the TSV (default 8)
    """

    def __init__(self, *args, cons_lambda=0.1, cons_warmup_steps=100,
                 cons_log_every=100, cons_instance_col=7, cons_partner_col=8,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.cons_lambda = float(cons_lambda)
        self.cons_warmup_steps = int(cons_warmup_steps)
        self.cons_log_every = int(cons_log_every)
        self.instance_col = int(cons_instance_col)
        self.partner_col = int(cons_partner_col)
        self.consistency = None      # built on first use
        self._warned = False

    def _build_term(self):
        inverse = self.vocabulary.inverse_namespaces[self.task]
        label_order = [inverse[i] for i in range(self.nlabels)]
        logger.info("Consistency loss: label order " + str(label_order))
        self.consistency = ConsistencyTerm(
            label_order,
            lam=self.cons_lambda,
            warmup_steps=self.cons_warmup_steps,
            log_every=self.cons_log_every,
        )

    def _read_ids(self, full_data, device):
        instance, partner = [], []
        for row in full_data:
            try:
                instance.append(int(row[self.instance_col]))
                partner.append(int(row[self.partner_col]))
            except (IndexError, ValueError):
                instance.append(-1)
                partner.append(-1)
        return (torch.tensor(instance, device=device),
                torch.tensor(partner, device=device))

    def forward(self, mlm_out, mask, gold=None, full_data=None):
        out_dict = super().forward(mlm_out, mask, gold, full_data)

        use = (self.training and gold is not None and full_data is not None
               and self.cons_lambda > 0.0)
        if not use:
            return out_dict

        logits = out_dict["logits"]
        if logits.shape[0] != len(full_data):
            if not self._warned:
                logger.warning("Consistency loss skipped: batch size of logits "
                               "does not match full_data")
                self._warned = True
            return out_dict

        if self.consistency is None:
            self._build_term()
        instance_idx, partner_idx = self._read_ids(full_data, logits.device)
        out_dict["loss"] = out_dict["loss"] + self.consistency(
            logits, instance_idx, partner_idx)
        return out_dict