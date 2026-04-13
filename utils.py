import torch
from torch import Tensor
from torch_scatter import scatter_max, scatter_softmax
from torch_sparse import SparseTensor
from typing import List, Tuple


class PermIterator:
    def __init__(self, device, size, bs, training=True) -> None:
        self.bs = bs
        self.training = training
        self.idx = torch.randperm(size, device=device) if training else torch.arange(size, device=device)

    def __len__(self):
        return (self.idx.shape[0] + (self.bs - 1) * (not self.training)) // self.bs

    def __iter__(self):
        self.ptr = 0
        return self

    def __next__(self):
        if self.ptr + self.bs * self.training > self.idx.shape[0]:
            raise StopIteration
        ret = self.idx[self.ptr : self.ptr + self.bs]
        self.ptr += self.bs
        return ret


def sparsesample(adj: SparseTensor, deg: int) -> SparseTensor:
    rowptr, col, _ = adj.csr()
    rowcount = adj.storage.rowcount()
    mask = rowcount > 0
    rowcount = rowcount[mask]
    rowptr = rowptr[:-1][mask]

    rand = torch.rand((rowcount.size(0), deg), device=col.device)
    rand.mul_(rowcount.to(rand.dtype).reshape(-1, 1))
    rand = rand.to(torch.long)
    rand.add_(rowptr.reshape(-1, 1))

    samplecol = col[rand]
    samplerow = torch.arange(adj.size(0), device=adj.device())[mask]
    return (
        SparseTensor(row=samplerow.reshape(-1, 1).expand(-1, deg).flatten(), col=samplecol.flatten(), sparse_sizes=adj.sparse_sizes())
        .to_device(adj.device())
        .coalesce()
        .fill_value_(1.0)
    )


def sparsesample2(adj: SparseTensor, deg: int) -> SparseTensor:
    rowptr, col, _ = adj.csr()
    rowcount = adj.storage.rowcount()
    mask = rowcount > deg
    rowcount = rowcount[mask]
    rowptr = rowptr[:-1][mask]

    rand = torch.rand((rowcount.size(0), deg), device=col.device)
    rand.mul_(rowcount.to(rand.dtype).reshape(-1, 1))
    rand = rand.to(torch.long)
    rand.add_(rowptr.reshape(-1, 1))

    samplecol = col[rand].flatten()
    samplerow = torch.arange(adj.size(0), device=adj.device())[mask].reshape(-1, 1).expand(-1, deg).flatten()

    mask = torch.logical_not(mask)
    nosamplerow, nosamplecol = adj[mask].coo()[:2]
    nosamplerow = torch.arange(adj.size(0), device=adj.device())[mask][nosamplerow]

    return (
        SparseTensor(row=torch.cat((samplerow, nosamplerow)), col=torch.cat((samplecol, nosamplecol)), sparse_sizes=adj.sparse_sizes())
        .to_device(adj.device())
        .fill_value_(1.0)
        .coalesce()
    )


def sparsesample_reweight(adj: SparseTensor, deg: int) -> SparseTensor:
    rowptr, col, _ = adj.csr()
    rowcount = adj.storage.rowcount()
    mask = rowcount > deg
    rowcount = rowcount[mask]
    rowptr = rowptr[:-1][mask]

    rand = torch.rand((rowcount.size(0), deg), device=col.device)
    rand.mul_(rowcount.to(rand.dtype).reshape(-1, 1))
    rand = rand.to(torch.long)
    rand.add_(rowptr.reshape(-1, 1))

    samplecol = col[rand].flatten()
    samplerow = torch.arange(adj.size(0), device=adj.device())[mask].reshape(-1, 1).expand(-1, deg).flatten()
    samplevalue = (rowcount * (1 / deg)).reshape(-1, 1).expand(-1, deg).flatten()

    mask = torch.logical_not(mask)
    nosamplerow, nosamplecol = adj[mask].coo()[:2]
    nosamplerow = torch.arange(adj.size(0), device=adj.device())[mask][nosamplerow]

    return (
        SparseTensor(
            row=torch.cat((samplerow, nosamplerow)),
            col=torch.cat((samplecol, nosamplecol)),
            value=torch.cat((samplevalue, torch.ones_like(nosamplerow))),
            sparse_sizes=adj.sparse_sizes(),
        )
        .to_device(adj.device())
        .coalesce()
    )


def elem2spm(element: Tensor, sizes: List[int]) -> SparseTensor:
    col = torch.bitwise_and(element, 0xFFFFFFFF)
    row = torch.bitwise_right_shift(element, 32)
    return SparseTensor(row=row, col=col, sparse_sizes=sizes).to_device(element.device).fill_value_(1.0)


def spm2elem(spm: SparseTensor) -> Tensor:
    return torch.bitwise_left_shift(spm.storage.row(), 32).add_(spm.storage.col())


def spmoverlap_(adj1: SparseTensor, adj2: SparseTensor) -> SparseTensor:
    assert adj1.sizes() == adj2.sizes()
    element1 = spm2elem(adj1)
    element2 = spm2elem(adj2)

    if element2.shape[0] > element1.shape[0]:
        element1, element2 = element2, element1

    idx = torch.searchsorted(element1[:-1], element2)
    mask = element1[idx] == element2
    return elem2spm(element2[mask], adj1.sizes())


def spmnotoverlap_(adj1: SparseTensor, adj2: SparseTensor) -> Tuple[SparseTensor, SparseTensor]:
    element1 = spm2elem(adj1)
    element2 = spm2elem(adj2)

    idx = torch.searchsorted(element1[:-1], element2)
    matchedmask = element1[idx] == element2

    maskelem1 = torch.ones_like(element1, dtype=torch.bool)
    maskelem1[idx[matchedmask]] = 0
    retelem1 = element1[maskelem1]
    retelem2 = element2[torch.logical_not(matchedmask)]
    return elem2spm(retelem1, adj1.sizes()), elem2spm(retelem2, adj2.sizes())


def spmoverlap_notoverlap_(adj1: SparseTensor, adj2: SparseTensor) -> Tuple[SparseTensor, SparseTensor, SparseTensor]:
    element1 = spm2elem(adj1)
    element2 = spm2elem(adj2)

    if element1.shape[0] == 0:
        retoverlap = element1
        retelem1 = element1
        retelem2 = element2
    else:
        idx = torch.searchsorted(element1[:-1], element2)
        matchedmask = element1[idx] == element2

        maskelem1 = torch.ones_like(element1, dtype=torch.bool)
        maskelem1[idx[matchedmask]] = 0
        retelem1 = element1[maskelem1]
        retoverlap = element2[matchedmask]
        retelem2 = element2[torch.logical_not(matchedmask)]

    sizes = adj1.sizes()
    return elem2spm(retoverlap, sizes), elem2spm(retelem1, sizes), elem2spm(retelem2, sizes)


def adjoverlap(
    adj1: SparseTensor,
    adj2: SparseTensor,
    tarei: Tensor,
    filled1: bool = False,
    calresadj: bool = True,
    cnsampledeg: int = -1,
    ressampledeg: int = -1,
):
    adj1 = adj1[tarei[0]]
    adj2 = adj2[tarei[1]]
    if calresadj:
        adjoverlap, adjres1, adjres2 = spmoverlap_notoverlap_(adj1, adj2)
        if cnsampledeg > 0:
            adjoverlap = sparsesample_reweight(adjoverlap, cnsampledeg)
        if ressampledeg > 0:
            adjres1 = sparsesample_reweight(adjres1, ressampledeg)
            adjres2 = sparsesample_reweight(adjres2, ressampledeg)
        return adjoverlap, adjres1, adjres2

    adjoverlap = spmoverlap_(adj1, adj2)
    if cnsampledeg > 0:
        adjoverlap = sparsesample_reweight(adjoverlap, cnsampledeg)
    return adjoverlap


def concatenate_and_normalize(*matrices):
    row_count = matrices[0].size(0)
    for mat in matrices:
        assert mat.size(0) == row_count, "All matrices must have the same number of rows."

    merged_matrix = matrices[0]
    for mat in matrices[1:]:
        merged_matrix = merged_matrix + mat
    row, col, val = merged_matrix.coo()
    normalized_vals = softmax_normalize_with_temperature(val, row, 0.25)
    return SparseTensor(row=row, col=col, value=normalized_vals, sparse_sizes=(row_count, matrices[0].size(1))).coalesce()


def normalize_dense_vector(dense_vector: torch.Tensor, a: float, b: float) -> torch.Tensor:
    if dense_vector.numel() == 0:
        return torch.empty(0)

    clip_value = dense_vector.quantile(0.9)
    dense_vector = dense_vector.clamp(max=clip_value)
    min_val = dense_vector.min()
    max_val = dense_vector.max()

    if max_val == min_val:
        return torch.full_like(dense_vector, (a + b) / 2)

    return a + (dense_vector - min_val) * (b - a) / (max_val - min_val)


def topk_normalize(concatenated_vals, concatenated_rows, K: int):
    unique_rows = torch.unique(concatenated_rows)
    masked_vals = torch.zeros_like(concatenated_vals)

    for row in unique_rows:
        row_mask = concatenated_rows == row
        row_indices = torch.nonzero(row_mask, as_tuple=False).squeeze()
        row_vals = concatenated_vals[row_indices]

        if row_vals.numel() > K:
            topk_vals, topk_indices = torch.topk(row_vals, K)
            masked_vals[row_indices[topk_indices]] = topk_vals
        else:
            masked_vals[row_indices] = row_vals

    masked_vals[masked_vals == 0] = float("-inf")
    return scatter_softmax(masked_vals, concatenated_rows, dim=0)


def topk_normalize_matrixization(
    src: torch.Tensor,
    index: torch.Tensor,
    K: int,
    dim: int = -1,
    dim_size: int = None,
    fill_value: int = -1,
) -> torch.Tensor:
    if not torch.is_floating_point(src):
        raise ValueError("`scatter_topk` can only be computed over tensors with floating point data types.")

    topk_indices = []
    remaining_scores = src.clone()

    for _ in range(K):
        current_max_value, current_max_index = scatter_max(remaining_scores, index, dim=dim, dim_size=dim_size)
        invalid_indices = current_max_index == remaining_scores.size(0)
        current_max_index[invalid_indices] = fill_value
        current_max_per_element = current_max_value.gather(dim, index)
        topk_indices.append(current_max_index)
        remaining_scores = remaining_scores.masked_fill(current_max_per_element == remaining_scores, float("-inf"))

    topk_indices = torch.stack(topk_indices, dim=-1).float()
    topk_indices[topk_indices == fill_value] = float("nan")
    flattened = topk_indices.flatten()
    flattened = flattened[~torch.isnan(flattened)]

    unique_elements, counts = torch.unique(flattened, return_counts=True)
    if torch.any(counts > 1):
        raise ValueError("The matrix contains duplicate elements.")

    masked_vals = torch.full_like(src, float("-inf"))
    masked_vals[unique_elements.long()] = src[unique_elements.long()]
    return scatter_softmax(masked_vals, index, dim=0)


def softmax_normalize_with_temperature(src: torch.Tensor, index: torch.Tensor, temperature: float = 1, dim: int = -1) -> torch.Tensor:
    if not torch.is_floating_point(src):
        raise ValueError("`softmax_normalize_with_temperature` only supports floating-point tensors.")
    return scatter_softmax(src / temperature, index, dim=dim)
