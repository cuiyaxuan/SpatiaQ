import torch
import torch.nn.functional as F

def mask_genes(X, gene_dim, mask_ratio):
    X_masked = X.clone()
    mask = torch.rand_like(X[:, :gene_dim]) < mask_ratio
    X_masked[:, :gene_dim] = X_masked[:, :gene_dim].masked_fill(mask, 0)
    return X_masked, mask


def spatial_consistency_loss(probs, neighbors):
    neigh_idx = neighbors[:, 1:] 
    if neigh_idx.numel() == 0:
        return probs.sum() * 0.0
    neighbor_probs = probs[neigh_idx] # [N, K, C]
    diff = probs.unsqueeze(1) - neighbor_probs # [N, 1, C] - [N, K, C]
    return (diff.pow(2)).mean()


def noise_consistency_loss(logits1, logits2):
    log_p1 = F.log_softmax(logits1, dim=1)
    log_p2 = F.log_softmax(logits2, dim=1)
    p1 = log_p1.exp()
    p2 = log_p2.exp()
    return 0.5 * (
        F.kl_div(log_p1, p2, reduction='batchmean')
        + F.kl_div(log_p2, p1, reduction='batchmean')
    )
