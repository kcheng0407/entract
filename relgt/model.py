import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn.dense.linear import Linear
from torch_geometric.nn import MLP

from codebook import VectorQuantizerEMA
from einops import rearrange
from local_module import LocalModule

from torch_frame.data.stats import StatType
from typing import Dict, Any, List

from encoders import NeighborNodeTypeEncoder, NeighborHopEncoder, NeighborTimeEncoder, NeighborTfsEncoder, GNNPEEncoder


class RelGTLayer(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        local_num_layers,
        global_dim,
        num_nodes,
        heads=1,
        concat=True,
        ff_dropout=0.0,
        attn_dropout=0.0,
        edge_dim=None,
        conv_type="local",
        num_centroids=None,
        sample_node_len=100,
        use_profile=False,
        **kwargs,
    ):
        super(RelGTLayer, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.local_num_layers = local_num_layers
        self.heads = heads
        self.concat = concat
        self.ff_dropout = ff_dropout
        self.attn_dropout = attn_dropout
        self.edge_dim = edge_dim
        self.conv_type = conv_type
        self.num_centroids = num_centroids
        self._alpha = None
        self.sample_node_len = sample_node_len
        self.use_profile = use_profile

        self.local_module = LocalModule(
            seq_len=self.sample_node_len,
            input_dim=in_channels,
            n_layers=local_num_layers,
            num_heads=heads,
            hidden_dim=out_channels,
            dropout_rate=ff_dropout,
            attention_dropout_rate=attn_dropout
        )
        self.layer_norm_local = nn.LayerNorm(out_channels)

        if self.conv_type != "local":
            self.vq = VectorQuantizerEMA(num_centroids, global_dim, decay=0.99)
            c = torch.randint(0, num_centroids, (num_nodes,), dtype=torch.long)
            self.register_buffer("c_idx", c)
            self.attn_fn = F.softmax

            attn_channels = out_channels // heads

            self.lin_proj_g = Linear(in_channels, global_dim)
            self.lin_key_g = Linear(global_dim, heads * attn_channels)
            self.lin_query_g = Linear(global_dim, heads * attn_channels)
            self.lin_value_g = Linear(global_dim, heads * attn_channels)
            self.layer_norm_global = nn.LayerNorm(out_channels)

        # Profile branch: cross-attention from the seed to the history rows of its parents.
        # Same form as the global branch, with per-seed keys and values.
        if self.use_profile and self.conv_type != "local":
            attn_channels = out_channels // heads
            self.lin_proj_p = Linear(in_channels, global_dim)
            self.lin_query_p = Linear(global_dim, heads * attn_channels)
            self.lin_key_p = Linear(global_dim, heads * attn_channels)
            self.lin_value_p = Linear(global_dim, heads * attn_channels)
            self.layer_norm_profile = nn.LayerNorm(out_channels)

        self.reset_parameters()
        
    def reset_parameters(self):
        if self.conv_type != "local":
            self.lin_proj_g.reset_parameters()
            self.lin_key_g.reset_parameters()
            self.lin_query_g.reset_parameters()
            self.lin_value_g.reset_parameters()
            if hasattr(self, 'vq'):
                self.vq.reset_parameters()
        if self.use_profile and self.conv_type != "local":
            self.lin_proj_p.reset_parameters()
            self.lin_query_p.reset_parameters()
            self.lin_key_p.reset_parameters()
            self.lin_value_p.reset_parameters()
        if hasattr(self.local_module, 'reset_parameters'):
            self.local_module.reset_parameters()
            
    def forward(self, x_set, x, node_indices, mask=None, profile_encoded=None, profile_mask=None):
        if self.conv_type == "local":
            out = self.local_forward(x_set, mask=mask)
            out = self.layer_norm_local(out)

        elif self.conv_type == "global":
            out = self.global_forward(x, node_indices)
            out = self.layer_norm_global(out)

        elif self.conv_type == "full":
            out_local = self.local_forward(x_set, mask=mask)
            out_global = self.global_forward(x, node_indices)
            out_local = self.layer_norm_local(out_local)
            out_global = self.layer_norm_global(out_global)
            
            if self.use_profile and profile_encoded is not None:
                out_profile = self.profile_forward(x, profile_encoded, profile_mask)
                out_profile = self.layer_norm_profile(out_profile)
                out = torch.cat([out_local, out_global, out_profile], dim=1)
            else:
                out = torch.cat([out_local, out_global], dim=1)

        else:
            raise NotImplementedError

        return out

    def global_forward(self, x, batch_idx):
        d, h = self.out_channels, self.heads
        scale = 1.0 / math.sqrt(d)

        q_x = self.lin_proj_g(x)

        k_buf = self.vq.get_k()
        k_x = k_buf.detach().clone()
        v_buf = self.vq.get_v()
        v_x = v_buf.detach().clone()

        q = self.lin_query_g(q_x)
        k = self.lin_key_g(k_x)
        v = self.lin_value_g(v_x)

        q, k, v = map(lambda t: rearrange(t, "n (h d) -> h n d", h=h), (q, k, v))
        dots = torch.einsum("h i d, h j d -> h i j", q, k) * scale

        c, c_count = self.c_idx.unique(return_counts=True)
        centroid_count = torch.zeros(self.num_centroids, dtype=torch.long).to(x.device)
        centroid_count[c.to(torch.long)] = c_count
        dots = dots + torch.log(centroid_count.view(1, 1, -1))

        attn = self.attn_fn(dots, dim=-1)
        attn = F.dropout(attn, p=self.attn_dropout, training=self.training)

        out = torch.einsum("h i j, h j d -> h i d", attn, v)
        out = rearrange(out, "h n d -> n (h d)")

        if self.training:
            x_idx = self.vq.update(q_x)
            self.c_idx[batch_idx] = x_idx.squeeze().to(torch.long)

        return out

    def profile_forward(self, x, profile_encoded, profile_mask):
        """Cross-attention from the seed to the history rows of its parents.

        Same form as global_forward, except that the keys and values are the seed's own encoded
        history rows instead of the global centroids, and padded rows are masked.

        Args:
            x: [B, in_channels] - seed token representation
            profile_encoded: [B, 2*M, global_dim] - encoded history rows
            profile_mask: [B, 2*M] - True for valid, False for padding

        Returns:
            out: [B, out_channels]
        """
        d, h = self.out_channels, self.heads
        scale = 1.0 / math.sqrt(d // h)
        
        # Project the seed query
        q_x = self.lin_proj_p(x)  # [B, global_dim]
        
        # Keys and values from the history rows (already in global_dim space)
        k_x = profile_encoded  # [B, 2*M, global_dim]
        v_x = profile_encoded  # [B, 2*M, global_dim]
        
        # Q/K/V projections
        q = self.lin_query_p(q_x)  # [B, h*d]
        k = self.lin_key_p(k_x)    # [B, 2*M, h*d]
        v = self.lin_value_p(v_x)  # [B, 2*M, h*d]
        
        # Reshape for multi-head attention
        q = rearrange(q, "b (h d) -> b h 1 d", h=h)      # [B, h, 1, d]
        k = rearrange(k, "b m (h d) -> b h m d", h=h)    # [B, h, 2M, d]
        v = rearrange(v, "b m (h d) -> b h m d", h=h)    # [B, h, 2M, d]
        
        # Compute attention scores
        dots = torch.einsum("b h i d, b h j d -> b h i j", q, k) * scale  # [B, h, 1, 2M]
        
        # Apply padding mask
        if profile_mask is not None:
            mask_expanded = profile_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, 2M]
            dots = dots.masked_fill(~mask_expanded, float('-inf'))
        
        # Softmax (handles all-masked rows: softmax of all -inf = nan, catch below)
        attn = F.softmax(dots, dim=-1)  # [B, h, 1, 2M]
        
        # For samples with no valid history, softmax gives nan; replace with 0
        attn = attn.nan_to_num(0.0)
        attn = F.dropout(attn, p=self.attn_dropout, training=self.training)
        
        # Apply attention to values
        out = torch.einsum("b h i j, b h j d -> b h i d", attn, v)  # [B, h, 1, d]
        out = rearrange(out, "b h 1 d -> b (h d)")  # [B, out_channels]
        
        return out

    def local_forward(self, x_set, pretrain_token=False, mask=None):
        return self.local_module(x_set, pretrain_token, mask=mask)

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}({self.in_channels}, "
            f"{self.out_channels}, heads={self.heads}, "
            f"local_num_layers={self.local_num_layers})"
        )


class RelGT(torch.nn.Module):
    def __init__(
        self,
        num_nodes: int,
        max_neighbor_hop: int,
        node_type_map: Dict[str, int],
        col_names_dict: Dict[str, Dict[str, List[str]]],
        col_stats_dict: Dict[str, Dict[str, Dict[StatType, Any]]],
        local_num_layers: int,
        channels: int,
        out_channels: int,
        global_dim: int,
        heads: int = 4,
        ff_dropout: float = 0.0,
        attn_dropout: float = 0.0,
        conv_type: str = "full",
        ablate : str = "none",
        gnn_pe_dim : int = 0,
        num_centroids: int = 4096,
        sample_node_len: int = 100,
        agg_level: str = "none",
        use_profile: bool = False,
        profile_source_node_type: str = "transaction",
        args: Any = None,
    ):
        super(RelGT, self).__init__()

        # Counterparty bound: with agg_level="two" the tokens of a group (an event and its
        # counterparty) are mean-pooled into one token before the local self-attention.
        if agg_level not in ("none", "two"):
            raise ValueError(f"agg_level must be 'none' or 'two', got {agg_level!r}")
        self.agg_level = agg_level
        self.use_profile = use_profile
        # Table that the history rows of the profile branch come from. They are encoded with
        # that table's own feature encoder: the seed table on interaction-level tasks, the
        # task's history table on entity-level tasks.
        self.profile_source_node_type = profile_source_node_type
        self.max_neighbor_hop = max_neighbor_hop
        self.node_type_map = node_type_map
        num_node_types = len(node_type_map) + 1 # extra element for mask token
        num_hop_types = self.max_neighbor_hop + 1 # extra element for mask token
        
        self.type_encoder = NeighborNodeTypeEncoder(embedding_dim=channels, node_type_map=self.node_type_map)
        self.hop_encoder = NeighborHopEncoder(embedding_dim=channels, max_neighbor_hop=self.max_neighbor_hop)
        self.time_encoder = NeighborTimeEncoder(embedding_dim=channels)
        self.tfs_encoder = NeighborTfsEncoder(channels=channels, node_type_map=self.node_type_map, col_names_dict=col_names_dict, col_stats_dict=col_stats_dict)
        self.pe_encoder = GNNPEEncoder(embedding_dim=channels, pe_dim=gnn_pe_dim)

        # Profile branch: project the encoded history rows into global_dim, the space the
        # centroids of the global branch live in
        if self.use_profile:
            self.profile_proj = nn.Linear(channels, global_dim)

        self.layer_norm_type = nn.LayerNorm(channels)
        self.layer_norm_hop = nn.LayerNorm(channels)
        self.layer_norm_time = nn.LayerNorm(channels)
        self.layer_norm_tfs = nn.LayerNorm(channels)
        self.layer_norm_pe = nn.LayerNorm(channels)
        
        hidden_channels = channels

        ablate_key_dict = {
            "type" : 0,
            "hop" : 1,
            "time" : 2,
            "tfs" : 3,
            "gnn" : 4,
        }
        self.ablate_idx = ablate_key_dict.get(ablate, None)
        # 5 encoders (type, hop, time, tfs, gnn), -1 if ablating one
        channel_mult = 5
        if self.ablate_idx is not None:
            channel_mult -= 1

        self.in_mixture = nn.Sequential(
            nn.Linear(channel_mult*channels, 2*channels),
            nn.ReLU(),
            nn.Linear(2*channels, channels)
        )
        
        self.convs = torch.nn.ModuleList()
        self.ffs = torch.nn.ModuleList()

        _overall_num_layers = 1
        for _ in range(_overall_num_layers):
            self.convs.append(
                RelGTLayer(
                    in_channels=hidden_channels,
                    out_channels=hidden_channels,
                    local_num_layers=local_num_layers,
                    global_dim=global_dim,
                    num_nodes=num_nodes,
                    heads=heads,
                    ff_dropout=ff_dropout,
                    attn_dropout=attn_dropout,
                    conv_type=conv_type,
                    num_centroids=num_centroids,
                    sample_node_len=sample_node_len,
                    use_profile=self.use_profile,
                )
            )
            # h_times: local=1, full=2, full+profile=3
            h_times = 2 if conv_type == "full" else 1
            if self.use_profile and conv_type == "full":
                h_times = 3

            self.ffs.append(
                nn.Sequential(
                    nn.BatchNorm1d(hidden_channels * h_times), # BN in
                    nn.Linear(h_times * hidden_channels, hidden_channels * 2),
                    nn.GELU(),
                    nn.Dropout(ff_dropout),
                    nn.Linear(hidden_channels * 2, hidden_channels),
                    nn.Dropout(ff_dropout),
                    nn.BatchNorm1d(hidden_channels), # BN out
                )
            )

        # supervised task head
        self.head = MLP(
            channels,
            hidden_channels=channels,
            out_channels=out_channels,
            num_layers=2,
        )

    def reset_parameters(self):
        self.type_encoder.reset_parameters()
        self.hop_encoder.reset_parameters()
        self.time_encoder.reset_parameters()
        self.tfs_encoder.reset_parameters()
        self.pe_encoder.reset_parameters()
        if self.use_profile:
            self.profile_proj.reset_parameters()

        for layer in self.in_mixture:
            if hasattr(layer, 'reset_parameters'):
                layer.reset_parameters()

        for conv in self.convs:
            conv.reset_parameters()
        for ff in self.ffs:
            if hasattr(ff, 'reset_parameters'):
                ff.reset_parameters()

        self.head.reset_parameters()

    def forward(self,
                neighbor_types,
                node_indices,
                neighbor_hops,
                neighbor_times,
                grouped_tf_dict,
                edge_index=None,
                batch=None,
                neighbor_groups=None,
                profile_data=None,
                ):

        neighbor_tfs = self.layer_norm_tfs(self.tfs_encoder(grouped_tf_dict, neighbor_types))
        neighbor_types = self.layer_norm_type(self.type_encoder(neighbor_types.long()))
        neighbor_hops = self.layer_norm_hop(self.hop_encoder(neighbor_hops.long()))
        neighbor_times = self.layer_norm_time(self.time_encoder(neighbor_times.float()))
        neighbor_subgraph_pe = self.layer_norm_pe(self.pe_encoder(edge_index, batch))

        cat_list = [neighbor_types, neighbor_hops, neighbor_times, neighbor_tfs, neighbor_subgraph_pe]

        if self.ablate_idx is not None:
            cat_list.pop(self.ablate_idx)
        x_set = torch.cat(cat_list, dim=-1)
        x_set = self.in_mixture(x_set)

        # Counterparty bound: pool the K tokens into one token per group. Pooling acts on the
        # fused tokens, after the five per-token encoders and the subgraph PE.
        agg_mask = None
        if self.agg_level != "none":
            x_set, agg_mask = self._aggregate(x_set, neighbor_groups)

        x = x_set[:, 0, :] # select seed token representation (group 0)

        # Profile branch: encode the seed's history rows into global_dim
        profile_encoded_proj = None
        profile_mask = None
        if self.use_profile and profile_data is not None and profile_data.get("profile_tf") is not None:
            profile_tx_indices = profile_data["profile_tx_indices"]
            profile_valid_mask = profile_data["profile_valid_mask"]
            profile_tf = profile_data["profile_tf"]
            profile_rel_times = profile_data.get("profile_rel_times")
            
            B, two_M = profile_tx_indices.shape
            device = x.device
            
            # Encode the rows with the feature encoder of the table they come from
            _pst = self.profile_source_node_type
            tx_encoder = self.tfs_encoder.encoders[_pst] if _pst in self.tfs_encoder.encoders else None
            if tx_encoder is not None:
                profile_tf = profile_tf.to(device=device)
                for st, tensor in profile_tf.feat_dict.items():
                    if not tensor.is_cuda:
                        tensor = tensor.to(device)
                    # replace missing values, as the token path does
                    if tensor.is_floating_point():
                        tensor = torch.nan_to_num(
                            tensor, nan=0.0, posinf=1e6, neginf=-1e6
                        )
                    profile_tf.feat_dict[st] = tensor
                
                # Encode: [B*2M, channels]
                profile_tfs_flat = tx_encoder(profile_tf)
                profile_tfs = profile_tfs_flat.view(B, two_M, -1)  # [B, 2*M, ch]
                
                # Encode relative time using shared time_encoder
                if profile_rel_times is not None:
                    profile_rel_times = profile_rel_times.to(device)
                else:
                    profile_rel_times = torch.zeros(B, two_M, device=device)
                profile_time_enc = self.time_encoder(profile_rel_times.float())  # [B, 2*M, ch]
                
                # Sum the feature and time encodings (no type, hop or positional encoding)
                profile_combined = profile_tfs + profile_time_enc  # [B, 2*M, ch]
                
                # Zero out padding positions
                pad_mask = ~profile_valid_mask
                profile_combined = profile_combined.masked_fill(pad_mask.unsqueeze(-1), 0.0)
                
                # Project to global_dim (the space of the global centroids)
                profile_encoded_proj = self.profile_proj(profile_combined)  # [B, 2*M, global_dim]
                profile_mask = profile_valid_mask  # [B, 2*M]
        
        for i, conv in enumerate(self.convs):
            x_set = conv(x_set, x, node_indices, mask=agg_mask,
                        profile_encoded=profile_encoded_proj, profile_mask=profile_mask)
            x_set = self.ffs[i](x_set)
        x_set = self.head(x_set)

        return x_set

    def _aggregate(self, x_set, neighbor_groups):
        """Mean-pool the token set x_set [B,K,ch] into one token per group.

        Group ids are contiguous per sample and the seed is always group 0, so x_agg[:,0] stays
        the seed token.

        Returns:
            x_agg: [B, Gmax, ch] pooled group tokens (Gmax = largest group count in the batch).
            mask:  bool [B, Gmax], True = valid token to attend; False for the empty groups of
                   samples with fewer than Gmax groups.
        """
        B, K, ch = x_set.shape
        device = x_set.device
        seg = neighbor_groups.long()  # [B,K]
        Gmax = int(seg.max().item()) + 1

        counts = torch.zeros(B, Gmax, device=device)
        counts.scatter_add_(1, seg, torch.ones(B, K, device=device))

        x_agg = torch.zeros(B, Gmax, ch, device=device)
        x_agg.scatter_add_(1, seg.unsqueeze(-1).expand(B, K, ch), x_set)
        x_agg = x_agg / counts.clamp(min=1.0).unsqueeze(-1)

        valid = counts > 0
        return x_agg, valid

    def global_forward(self, x, pos_enc, node_indices):
        raise NotImplementedError
        x = self.fc_in(x)
        for i, conv in enumerate(self.convs):
            x = conv.global_forward(x, pos_enc, node_indices)
            x = self.ffs[i](x)
        x = self.fc_out(x)
        return x