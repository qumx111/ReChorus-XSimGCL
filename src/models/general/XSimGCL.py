# -*- coding: UTF-8 -*-
"""XSimGCL: extremely simple graph contrastive learning for recommendation.

Reference:
    Yu et al., "XSimGCL: Towards Extremely Simple Graph Contrastive Learning
    for Recommendation", IEEE TKDE, 2023. arXiv:2209.02544.

This implementation follows the official SELFRec implementation while being
integrated into the ReChorus framework.  The recommendation backbone is
LightGCN; contrastive views are created by injecting sign-aware uniform noise
into the aggregated embeddings, and the contrastive view is taken from an
intermediate GNN layer (cross-layer contrast).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.BaseModel import GeneralModel
from models.general.LightGCN import LightGCNBase


def info_nce(view1: torch.Tensor, view2: torch.Tensor, temperature: float) -> torch.Tensor:
    """Row-wise InfoNCE used by the official XSimGCL implementation."""
    view1 = F.normalize(view1, dim=-1)
    view2 = F.normalize(view2, dim=-1)
    logits = (view1 @ view2.transpose(0, 1)) / temperature
    return -torch.diagonal(F.log_softmax(logits, dim=1)).mean()


class XSimGCL_Encoder(nn.Module):
    """LightGCN encoder with noise-based augmentation and cross-layer views."""

    def __init__(self, user_count, item_count, emb_size, norm_adj, n_layers,
                 eps=0.1, layer_cl=1, include_initial=False, device=None):
        super(XSimGCL_Encoder, self).__init__()
        self.user_count = user_count
        self.item_count = item_count
        self.emb_size = emb_size
        self.n_layers = n_layers
        self.eps = eps
        self.layer_cl = layer_cl
        self.include_initial = include_initial
        self.device = device or torch.device('cpu')

        initializer = nn.init.xavier_uniform_
        self.embedding_dict = nn.ParameterDict({
            'user_emb': nn.Parameter(initializer(torch.empty(user_count, emb_size))),
            'item_emb': nn.Parameter(initializer(torch.empty(item_count, emb_size))),
        })

        coo = norm_adj.tocoo()
        indices = torch.LongTensor(np.vstack([coo.row, coo.col]))
        values = torch.FloatTensor(coo.data)
        sparse_adj = torch.sparse_coo_tensor(indices, values, tuple(coo.shape)).coalesce()
        # register_buffer makes .to(device) work transparently.
        self.register_buffer('sparse_norm_adj', sparse_adj)

    def forward(self, perturbed=False):
        ego_embeddings = torch.cat(
            [self.embedding_dict['user_emb'], self.embedding_dict['item_emb']], dim=0
        )
        initial_embeddings = ego_embeddings
        all_embeddings = []
        cl_embeddings = initial_embeddings
        cl_layer = min(max(self.layer_cl - 1, 0), self.n_layers - 1)

        for k in range(self.n_layers):
            ego_embeddings = torch.sparse.mm(self.sparse_norm_adj, ego_embeddings)
            if perturbed:
                noise = torch.rand_like(ego_embeddings)
                ego_embeddings = ego_embeddings + torch.sign(ego_embeddings) * F.normalize(noise, dim=-1) * self.eps
                if k == cl_layer:
                    cl_embeddings = ego_embeddings
            all_embeddings.append(ego_embeddings)

        if self.include_initial:
            all_embeddings = [initial_embeddings] + all_embeddings
        final_embeddings = torch.stack(all_embeddings, dim=1).mean(dim=1)

        user_emb, item_emb = torch.split(final_embeddings, [self.user_count, self.item_count], dim=0)
        if perturbed:
            user_cl, item_cl = torch.split(cl_embeddings, [self.user_count, self.item_count], dim=0)
            return user_emb, item_emb, user_cl, item_cl
        return user_emb, item_emb


class XSimGCL(GeneralModel):
    reader = 'BaseReader'
    runner = 'BaseRunner'
    extra_log_args = ['emb_size', 'n_layers', 'cl_rate', 'eps', 'tau', 'layer_cl']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=64,
                            help='Embedding dimension.')
        parser.add_argument('--n_layers', type=int, default=2,
                            help='Number of LightGCN propagation layers.')
        parser.add_argument('--cl_rate', type=float, default=0.2,
                            help='Weight of the InfoNCE contrastive loss.')
        parser.add_argument('--eps', type=float, default=0.1,
                            help='Noise magnitude for embedding augmentation.')
        parser.add_argument('--tau', type=float, default=0.2,
                            help='Temperature of InfoNCE.')
        parser.add_argument('--layer_cl', type=int, default=1,
                            help='GNN layer used as the contrastive view (l*).')
        parser.add_argument('--include_initial', type=int, default=0,
                            help='Whether to average the initial embeddings into the final representation.')
        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        GeneralModel.__init__(self, args, corpus)
        self.emb_size = args.emb_size
        self.n_layers = args.n_layers
        self.cl_rate = args.cl_rate
        self.eps = args.eps
        self.tau = args.tau
        self.layer_cl = args.layer_cl
        self.include_initial = bool(args.include_initial)
        self.norm_adj = LightGCNBase.build_adjmat(
            corpus.n_users, corpus.n_items, corpus.train_clicked_set
        )
        self.encoder = XSimGCL_Encoder(
            self.user_num, self.item_num, self.emb_size, self.norm_adj,
            self.n_layers, self.eps, self.layer_cl, self.include_initial, self.device
        )

    def forward(self, feed_dict):
        user_ids = feed_dict['user_id']
        item_ids = feed_dict['item_id']
        out_dict = {}

        if self.training:
            user_emb, item_emb, user_cl, item_cl = self.encoder(perturbed=True)
            user_sparse = torch.unique(user_ids)
            item_sparse = torch.unique(item_ids.reshape(-1))
            cl_loss = (
                info_nce(user_emb[user_sparse], user_cl[user_sparse], self.tau)
                + info_nce(item_emb[item_sparse], item_cl[item_sparse], self.tau)
            )
            out_dict['cl_loss'] = cl_loss
        else:
            user_emb, item_emb = self.encoder(perturbed=False)

        prediction = (user_emb[user_ids][:, None, :] * item_emb[item_ids]).sum(dim=-1)
        out_dict['prediction'] = prediction.view(feed_dict['batch_size'], -1)
        return out_dict

    def loss(self, out_dict):
        rec_loss = GeneralModel.loss(self, out_dict)
        cl_loss = out_dict.get('cl_loss', torch.zeros((), device=out_dict['prediction'].device))
        return rec_loss + self.cl_rate * cl_loss
