'''
Popularity de-confounding head for PFoodReq (baseline do(P=0)).

The recommendation score is modelled with two additive branches:

    s_q : semantic matching effect produced by the BAMnet backbone.
    s_p : popularity effect, s_p = w_p * pop, the spurious effect of item
          popularity P that we remove at inference.

The score is the additive fusion s_q + s_p.  Because the popularity branch has
no bias term, the counterfactual intervention do(P=0) sets s_p = 0, so at
inference the score reduces exactly to the matching score s_q.
'''
import torch
import torch.nn as nn


class CausalDebiasHead(nn.Module):
    def __init__(self, intervention=True):
        super(CausalDebiasHead, self).__init__()
        self.intervention = intervention
        # Popularity branch w_p: pop -> s_p (no bias so that do(P=0) => s_p = 0).
        self.pop_bias = nn.Linear(1, 1, bias=False)

    def forward(self, mem_hop_scores, pop_features, ans_mask, training):
        """Add the popularity effect to every hop score; remove it at inference.

        Args:
            mem_hop_scores: list of [B, C] matching-score tensors (one per hop).
            pop_features:   [B, C] or [B, C, 1] normalized popularity.
            ans_mask:       [B, C] 1 for real candidates, 0 for dummy padding.
            training:       bool, whether the model is in training mode.

        Returns:
            list of [B, C] scores (debiased to s_q at inference via do(P=0)).
        """
        if pop_features.dim() == 2:
            pop_features = pop_features.unsqueeze(-1)

        # Counterfactual intervention do(P=0) at inference time.
        if (not training) and self.intervention:
            pop_features = torch.zeros_like(pop_features)

        s_p = self.pop_bias(pop_features).squeeze(-1)           # [B, C]

        fused_scores = []
        for s_q in mem_hop_scores:
            effect = s_p
            if ans_mask is not None:
                effect = effect * ans_mask
            fused_scores.append(s_q + effect)
        return fused_scores
