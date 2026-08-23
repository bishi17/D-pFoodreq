import torch
import torch.nn as nn


class CausalDebiasHead(nn.Module):
    def __init__(self, intervention=True):
        super(CausalDebiasHead, self).__init__()
        self.intervention = intervention
        self.pop_bias = nn.Linear(1, 1, bias=False)

    def forward(self, mem_hop_scores, pop_features, ans_mask, training):
        if pop_features.dim() == 2:
            pop_features = pop_features.unsqueeze(-1)

        if (not training) and self.intervention:
            pop_features = torch.zeros_like(pop_features)

        s_p = self.pop_bias(pop_features).squeeze(-1)

        fused_scores = []
        for s_q in mem_hop_scores:
            effect = s_p
            if ans_mask is not None:
                effect = effect * ans_mask
            fused_scores.append(s_q + effect)
        return fused_scores
