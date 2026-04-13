import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_sparse
from torch import Tensor
from torch_geometric.nn import GCNConv
from torch_scatter import scatter_add
from torch_sparse import SparseTensor
from torch_sparse.matmul import spmm_add, spmm_max, spmm_mean
from typing import Final

from utils import adjoverlap, concatenate_and_normalize


class PureConv(nn.Module):
    aggr: Final[str]

    def __init__(self, indim, outdim, aggr="gcn") -> None:
        super().__init__()
        self.aggr = aggr
        if indim == outdim:
            self.lin = nn.Identity()
        else:
            raise NotImplementedError

    def forward(self, x, adj_t):
        x = self.lin(x)
        if self.aggr == "mean":
            return spmm_mean(adj_t, x)
        if self.aggr == "max":
            return spmm_max(adj_t, x)[0]
        if self.aggr == "sum":
            return spmm_add(adj_t, x)
        if self.aggr == "gcn":
            norm = torch.rsqrt_((1 + adj_t.sum(dim=-1))).reshape(-1, 1)
            x = norm * x
            x = spmm_add(adj_t, x) + x
            x = norm * x
            return x
        raise NotImplementedError


convdict = {
    "gcn": GCNConv,
    "gcn_cached": lambda indim, outdim: GCNConv(indim, outdim, cached=True),
    "sage": lambda indim, outdim: GCNConv(indim, outdim, aggr="mean", normalize=False, add_self_loops=False),
    "gin": lambda indim, outdim: GCNConv(indim, outdim, aggr="sum", normalize=False, add_self_loops=False),
    "max": lambda indim, outdim: GCNConv(indim, outdim, aggr="max", normalize=False, add_self_loops=False),
    "puremax": lambda indim, outdim: PureConv(indim, outdim, aggr="max"),
    "puresum": lambda indim, outdim: PureConv(indim, outdim, aggr="sum"),
    "puremean": lambda indim, outdim: PureConv(indim, outdim, aggr="mean"),
    "puregcn": lambda indim, outdim: PureConv(indim, outdim, aggr="gcn"),
    "none": None,
}

predictor_dict = {}


class DropEdge(nn.Module):
    def __init__(self, dp: float = 0.0) -> None:
        super().__init__()
        self.dp = dp

    def forward(self, edge_index: Tensor):
        if self.dp == 0:
            return edge_index
        mask = torch.rand_like(edge_index[0], dtype=torch.float) > self.dp
        return edge_index[:, mask]


class DropAdj(nn.Module):
    doscale: Final[bool]

    def __init__(self, dp: float = 0.0, doscale=True) -> None:
        super().__init__()
        self.dp = dp
        self.register_buffer("ratio", torch.tensor(1 / (1 - dp)))
        self.doscale = doscale

    def forward(self, adj: SparseTensor) -> SparseTensor:
        if self.dp < 1e-6 or not self.training:
            return adj
        mask = torch.rand_like(adj.storage.col(), dtype=torch.float) > self.dp
        adj = torch_sparse.masked_select_nnz(adj, mask, layout="coo")
        if self.doscale:
            if adj.storage.has_value():
                adj.storage.set_value_(adj.storage.value() * self.ratio, layout="coo")
            else:
                adj.fill_value_(1 / (1 - self.dp), dtype=torch.float)
        return adj


class GCN(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        num_layers,
        dropout,
        ln=False,
        res=False,
        max_x=-1,
        conv_fn="gcn",
        jk=False,
        edrop=0.0,
        xdropout=0.0,
        taildropout=0.0,
        noinputlin=False,
    ):
        super().__init__()
        self.adjdrop = DropAdj(edrop)

        if max_x >= 0:
            tmp = nn.Embedding(max_x + 1, hidden_channels)
            nn.init.orthogonal_(tmp.weight)
            self.xemb = nn.Sequential(tmp, nn.Dropout(dropout))
            in_channels = hidden_channels
        else:
            self.xemb = nn.Sequential(nn.Dropout(xdropout))
            if not noinputlin and ("pure" in conv_fn or num_layers == 0):
                self.xemb.append(nn.Linear(in_channels, hidden_channels))
                self.xemb.append(nn.Dropout(dropout, inplace=True) if dropout > 1e-6 else nn.Identity())

        self.res = res
        self.jk = jk
        if jk:
            self.register_parameter("jkparams", nn.Parameter(torch.randn((num_layers,))))

        if num_layers == 0 or conv_fn == "none":
            self.jk = False
            return

        convfn = convdict[conv_fn]
        lnfn = lambda dim, use_ln: nn.LayerNorm(dim) if use_ln else nn.Identity()

        if num_layers == 1:
            hidden_channels = out_channels

        self.convs = nn.ModuleList()
        self.lins = nn.ModuleList()
        if "pure" in conv_fn:
            self.convs.append(convfn(hidden_channels, hidden_channels))
            for _ in range(num_layers - 1):
                self.lins.append(nn.Identity())
                self.convs.append(convfn(hidden_channels, hidden_channels))
            self.lins.append(nn.Dropout(taildropout, True))
        else:
            self.convs.append(convfn(in_channels, hidden_channels))
            self.lins.append(nn.Sequential(lnfn(hidden_channels, ln), nn.Dropout(dropout, True), nn.ReLU(True)))
            for i in range(num_layers - 1):
                self.convs.append(convfn(hidden_channels, hidden_channels if i == num_layers - 2 else out_channels))
                if i < num_layers - 2:
                    self.lins.append(nn.Sequential(lnfn(hidden_channels if i == num_layers - 2 else out_channels, ln), nn.Dropout(dropout, True), nn.ReLU(True)))
                else:
                    self.lins.append(nn.Identity())

    def forward(self, x, adj_t):
        x = self.xemb(x)
        jkx = []
        for i, conv in enumerate(self.convs):
            x1 = self.lins[i](conv(x, self.adjdrop(adj_t)))
            if self.res and x1.shape[-1] == x.shape[-1]:
                x = x1 + x
            else:
                x = x1
            if self.jk:
                jkx.append(x)
        if self.jk:
            jkx = torch.stack(jkx, dim=0)
            x = torch.sum(jkx * self.jkparams.reshape(-1, 1, 1), dim=0)
        return x


class CNLinkPredictor(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        num_layers,
        dropout,
        edrop=0.0,
        ln=False,
        use_xlin=False,
        tailact=False,
        twolayerlin=False,
        beta=1.0,
    ):
        super().__init__()
        self.register_parameter("beta", nn.Parameter(beta * torch.ones((1))))
        self.dropadj = DropAdj(edrop)
        lnfn = lambda dim, use_ln: nn.LayerNorm(dim) if use_ln else nn.Identity()

        self.xlin = (
            nn.Sequential(
                nn.Linear(hidden_channels, hidden_channels),
                nn.Dropout(dropout, inplace=True),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_channels, hidden_channels),
                lnfn(hidden_channels, ln),
                nn.Dropout(dropout, inplace=True),
                nn.ReLU(inplace=True),
            )
            if use_xlin
            else lambda x: 0
        )

        self.xcnlin = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.Dropout(dropout, inplace=True),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels, hidden_channels),
            lnfn(hidden_channels, ln),
            nn.Dropout(dropout, inplace=True),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels, hidden_channels) if not tailact else nn.Identity(),
        )
        self.xijlin = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            lnfn(hidden_channels, ln),
            nn.Dropout(dropout, inplace=True),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels, hidden_channels) if not tailact else nn.Identity(),
        )
        self.lin = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            lnfn(hidden_channels, ln),
            nn.Dropout(dropout, inplace=True),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels, hidden_channels) if twolayerlin else nn.Identity(),
            lnfn(hidden_channels, ln) if twolayerlin else nn.Identity(),
            nn.Dropout(dropout, inplace=True) if twolayerlin else nn.Identity(),
            nn.ReLU(inplace=True) if twolayerlin else nn.Identity(),
            nn.Linear(hidden_channels, out_channels),
        )

        self.linked = nn.Linear(hidden_channels, hidden_channels)
        self.unlinked = nn.Linear(hidden_channels, hidden_channels)
        self.targeted = nn.Linear(hidden_channels, hidden_channels)

        self.num_heads = 1
        self.multi_head_a = nn.Parameter(torch.randn(1, self.num_heads, hidden_channels + hidden_channels))
        self.head_weights = nn.Parameter(torch.ones(self.num_heads) / self.num_heads)
        self.score_to_matrix = nn.Sequential(
            nn.Linear(3 * hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, 4),
            nn.Softplus(),
        )
        self.f_edge = nn.Sequential(nn.Linear(1, 8), nn.ReLU(), nn.Linear(8, 1))
        self.f_node = nn.Sequential(nn.Linear(1, 128), nn.ReLU(), nn.Linear(128, 1))
        self.g_phi = nn.Sequential(nn.Linear(1, 128), nn.ReLU(), nn.Linear(128, 1))
        self.alpha = nn.Parameter(torch.FloatTensor([0, 0]))
        self.initialize_weights()

    def initialize_weights(self):
        for layer in self.children():
            if isinstance(layer, nn.Sequential):
                for sublayer in layer:
                    if isinstance(sublayer, nn.Linear):
                        nn.init.kaiming_normal_(sublayer.weight, mode="fan_in", nonlinearity="relu")
                        if sublayer.bias is not None:
                            nn.init.zeros_(sublayer.bias)
                    elif isinstance(sublayer, nn.LayerNorm):
                        nn.init.ones_(sublayer.weight)
                        nn.init.zeros_(sublayer.bias)
            elif isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, mode="fan_in", nonlinearity="relu")
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.LayerNorm):
                nn.init.ones_(layer.weight)
                nn.init.zeros_(layer.bias)

        nn.init.kaiming_normal_(self.multi_head_a, mode="fan_in", nonlinearity="relu")
        with torch.no_grad():
            self.head_weights.data.fill_(1.0 / self.num_heads)

        for module in [self.f_edge, self.f_node, self.g_phi]:
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.kaiming_normal_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)

        nn.init.constant_(self.alpha, 0)

    def multi_head_attention(self, x_cat):
        x_cat_expanded = x_cat.unsqueeze(1).expand(-1, self.num_heads, -1)
        attention_scores = torch.sum(x_cat_expanded * self.multi_head_a, dim=-1)
        attention_scores = F.leaky_relu(attention_scores)
        head_weights = F.softmax(self.head_weights, dim=0)
        return torch.sum(attention_scores * head_weights.unsqueeze(0), dim=1)

    def compute_feat(self, x, adj, tar_ei):
        adj = self.dropadj(adj)
        w, u, v = adjoverlap(adj, adj, tar_ei)
        xi = x[tar_ei[0]]
        xj = x[tar_ei[1]]
        potu = u.coo()
        potv = v.coo()
        potw = w.coo()

        iu = torch.stack((tar_ei[0][potu[0]], potu[1]))
        ju = torch.stack((tar_ei[1][potu[0]], potu[1]))
        iv = torch.stack((tar_ei[0][potv[0]], potv[1]))
        jv = torch.stack((tar_ei[1][potv[0]], potv[1]))
        iw = torch.stack((tar_ei[0][potw[0]], potw[1]))
        jw = torch.stack((tar_ei[1][potw[0]], potw[1]))

        u_Xi = x[iu[0]]
        u_Xj = x[ju[0]]
        u_Xu = x[iu[1]]
        v_Xi = x[iv[0]]
        v_Xj = x[jv[0]]
        v_Xv = x[iv[1]]
        w_Xi = x[iw[0]]
        w_Xj = x[jw[0]]
        w_Xw = x[iw[1]]

        u_Xiu = torch.cat((self.linked(u_Xu), self.linked(u_Xi)), dim=-1)
        u_Xju = torch.cat((self.unlinked(u_Xu), self.unlinked(u_Xj)), dim=-1)
        u_Xiju = torch.cat((self.targeted(u_Xi), self.targeted(u_Xj), self.targeted(u_Xu)), dim=-1)
        score_iu = self.multi_head_attention(u_Xiu)
        score_ju = self.multi_head_attention(u_Xju)

        v_Xiv = torch.cat((self.unlinked(v_Xv), self.unlinked(v_Xi)), dim=-1)
        v_Xjv = torch.cat((self.linked(v_Xv), self.linked(v_Xj)), dim=-1)
        v_Xijv = torch.cat((self.targeted(v_Xi), self.targeted(v_Xj), self.targeted(v_Xv)), dim=-1)
        score_iv = self.multi_head_attention(v_Xiv)
        score_jv = self.multi_head_attention(v_Xjv)

        w_Xiw = torch.cat((self.linked(w_Xw), self.linked(w_Xi)), dim=-1)
        w_Xjw = torch.cat((self.linked(w_Xw), self.linked(w_Xj)), dim=-1)
        w_Xijw = torch.cat((self.targeted(w_Xi), self.targeted(w_Xj), self.targeted(w_Xw)), dim=-1)
        score_iw = self.multi_head_attention(w_Xiw)
        score_jw = self.multi_head_attention(w_Xjw)

        matrix_u_ij = self.score_to_matrix(u_Xiju).view(-1, 2, 2)
        matrix_v_ij = self.score_to_matrix(v_Xijv).view(-1, 2, 2)
        matrix_w_ij = self.score_to_matrix(w_Xijw).view(-1, 2, 2)

        vec_10 = torch.tensor([1.0, 0.0], device=matrix_u_ij.device).repeat(matrix_u_ij.size(0), 1)
        vec_01 = torch.tensor([0.0, 1.0], device=matrix_v_ij.device).repeat(matrix_v_ij.size(0), 1)
        vec_11 = torch.tensor([1.0, 1.0], device=matrix_w_ij.device).repeat(matrix_w_ij.size(0), 1)

        alpha_u = torch.bmm(vec_10.unsqueeze(1), matrix_u_ij).squeeze(1)
        alpha_v = torch.bmm(vec_01.unsqueeze(1), matrix_v_ij).squeeze(1)
        alpha_w = torch.bmm(vec_11.unsqueeze(1), matrix_w_ij).squeeze(1)

        alpha_iu, alpha_ju = alpha_u[:, 0], alpha_u[:, 1]
        alpha_iv, alpha_jv = alpha_v[:, 0], alpha_v[:, 1]
        alpha_iw, alpha_jw = alpha_w[:, 0], alpha_w[:, 1]

        eps = 1e-8
        alpha_u_sum = alpha_iu + alpha_ju + eps
        alpha_v_sum = alpha_iv + alpha_jv + eps
        alpha_w_sum = alpha_iw + alpha_jw + eps

        norm_alpha_iu = alpha_iu / alpha_u_sum
        norm_alpha_ju = alpha_ju / alpha_u_sum
        norm_alpha_iv = alpha_iv / alpha_v_sum
        norm_alpha_jv = alpha_jv / alpha_v_sum
        norm_alpha_iw = alpha_iw / alpha_w_sum
        norm_alpha_jw = alpha_jw / alpha_w_sum

        attn_v_ij = norm_alpha_iv * score_iv + norm_alpha_jv * score_jv
        attn_u_ij = norm_alpha_iu * score_iu + norm_alpha_ju * score_ju
        attn_w_ij = norm_alpha_iw * score_iw + norm_alpha_jw * score_jw

        score_w = w.set_value(attn_w_ij, layout="coo")
        score_v = v.set_value(attn_v_ij, layout="coo")
        score_u = u.set_value(attn_u_ij, layout="coo")
        normalize_sum_score = concatenate_and_normalize(score_w, score_v, score_u)

        xij = self.xijlin(xi * xj)
        x = x + self.xlin(x)
        xcn = spmm_add(normalize_sum_score, x)
        return self.lin(self.xcnlin(xcn) * self.beta + xij)

    def compute_struct(self, x, adj_aug, tar_ei):
        edge_index = adj_aug.coo()[:2]
        edge_weight = adj_aug.coo()[2] if adj_aug.has_value() else torch.ones_like(edge_index[0], dtype=torch.float)
        edge_weight = self.f_edge(edge_weight.unsqueeze(-1))
        node_struct_feat = scatter_add(edge_weight, edge_index[1], dim=0, dim_size=x.size(0))

        src_nodes = tar_ei[0]
        dst_nodes = tar_ei[1]

        src_neighbors = adj_aug[src_nodes].coo()
        src_edge_weight = src_neighbors[2] if adj_aug.has_value() else torch.ones_like(src_neighbors[0], dtype=torch.float)
        src_edge_weight = src_edge_weight * self.f_node(node_struct_feat[src_neighbors[1]]).squeeze()

        dst_neighbors = adj_aug[dst_nodes].coo()
        dst_edge_weight = dst_neighbors[2] if adj_aug.has_value() else torch.ones_like(dst_neighbors[0], dtype=torch.float)
        dst_edge_weight = dst_edge_weight * self.f_node(node_struct_feat[dst_neighbors[1]]).squeeze()

        src_mat = SparseTensor.from_edge_index(src_neighbors[:2], src_edge_weight, sparse_sizes=[src_nodes.size(0), x.size(0)])
        dst_mat = SparseTensor.from_edge_index(dst_neighbors[:2], dst_edge_weight, sparse_sizes=[dst_nodes.size(0), x.size(0)])
        struct_sim = (src_mat @ dst_mat.to_dense().t()).diag()
        return self.g_phi(struct_sim.unsqueeze(-1))

    def forward(self, x, adj, adj_aug, tar_ei):
        out_feat = self.compute_feat(x, adj, tar_ei)
        out_struct = self.compute_struct(x, adj_aug, tar_ei)
        alpha = F.softmax(self.alpha, dim=0)
        final_out = alpha[0] * out_struct + alpha[1] * out_feat
        return out_feat, out_struct, final_out


predictor_dict = {
    "cn1": CNLinkPredictor,
}
