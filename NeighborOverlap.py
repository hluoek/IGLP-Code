import argparse
import os
import random
import time
from functools import partial

import numpy as np
import scipy.sparse as ssp
import torch
import torch.nn.functional as F
from ogb.linkproppred import Evaluator
from torch.utils.tensorboard import SummaryWriter
from torch_geometric.utils import negative_sampling
from torch_sparse import SparseTensor

from model import GCN, convdict, predictor_dict
from ogbdataset import loaddataset
from utils import PermIterator


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train(model, predictor, data, split_edge, optimizer, batch_size, adj_aug, maskinput: bool = True):
    model.train()
    predictor.train()

    pos_train_edge = split_edge["train"]["edge"].to(data.x.device).t()
    total_loss = []
    adjmask = torch.ones_like(pos_train_edge[0], dtype=torch.bool)
    negedge = negative_sampling(data.edge_index.to(pos_train_edge.device), data.adj_t.sizes()[0])

    for perm in PermIterator(adjmask.device, adjmask.shape[0], batch_size):
        optimizer.zero_grad()
        if maskinput:
            adjmask[perm] = 0
            tei = pos_train_edge[:, adjmask]
            adj = SparseTensor.from_edge_index(tei, sparse_sizes=(data.num_nodes, data.num_nodes)).to_device(
                pos_train_edge.device, non_blocking=True
            )
            adjmask[perm] = 1
            adj = adj.to_symmetric()
        else:
            adj = data.adj_t

        h = model(data.x, adj)
        edge = pos_train_edge[:, perm]
        pos_out_feat, pos_out_struct, pos_out = predictor(h, adj, adj_aug, edge)
        edge = negedge[:, perm]
        neg_out_feat, neg_out_struct, neg_out = predictor(h, adj, adj_aug, edge)

        pos_struct_loss = -F.logsigmoid(pos_out_struct).mean()
        neg_struct_loss = -F.logsigmoid(-neg_out_struct).mean()
        loss_struct = pos_struct_loss + neg_struct_loss

        pos_feat_loss = -F.logsigmoid(pos_out_feat).mean()
        neg_feat_loss = -F.logsigmoid(-neg_out_feat).mean()
        loss_feat = pos_feat_loss + neg_feat_loss

        pos_final_loss = -F.logsigmoid(pos_out).mean()
        neg_final_loss = -F.logsigmoid(-neg_out).mean()
        loss_final = pos_final_loss + neg_final_loss

        loss = loss_struct + loss_feat + loss_final
        loss.backward()
        optimizer.step()
        total_loss.append(loss)

    return np.average([value.item() for value in total_loss])


@torch.no_grad()
def test(model, predictor, data, split_edge, evaluator, batch_size, adj_aug, use_valedges_as_input, metric):
    model.eval()
    predictor.eval()

    pos_train_edge = split_edge["train"]["edge"].to(data.adj_t.device())
    pos_valid_edge = split_edge["valid"]["edge"].to(data.adj_t.device())
    neg_valid_edge = split_edge["valid"]["edge_neg"].to(data.adj_t.device())
    pos_test_edge = split_edge["test"]["edge"].to(data.adj_t.device())
    neg_test_edge = split_edge["test"]["edge_neg"].to(data.adj_t.device())

    adj = data.adj_t
    h = model(data.x, adj)

    pos_train_pred = torch.cat(
        [predictor(h, adj, adj_aug, pos_train_edge[perm].t())[2].squeeze().cpu() for perm in PermIterator(pos_train_edge.device, pos_train_edge.shape[0], batch_size, False)],
        dim=0,
    )
    pos_valid_pred = torch.cat(
        [predictor(h, adj, adj_aug, pos_valid_edge[perm].t())[2].squeeze().cpu() for perm in PermIterator(pos_valid_edge.device, pos_valid_edge.shape[0], batch_size, False)],
        dim=0,
    )
    neg_valid_pred = torch.cat(
        [predictor(h, adj, adj_aug, neg_valid_edge[perm].t())[2].squeeze().cpu() for perm in PermIterator(neg_valid_edge.device, neg_valid_edge.shape[0], batch_size, False)],
        dim=0,
    )

    if use_valedges_as_input:
        adj = data.full_adj_t
        h = model(data.x, adj)

    pos_test_pred = torch.cat(
        [predictor(h, adj, adj_aug, pos_test_edge[perm].t())[2].squeeze().cpu() for perm in PermIterator(pos_test_edge.device, pos_test_edge.shape[0], batch_size, False)],
        dim=0,
    )
    neg_test_pred = torch.cat(
        [predictor(h, adj, adj_aug, neg_test_edge[perm].t())[2].squeeze().cpu() for perm in PermIterator(neg_test_edge.device, neg_test_edge.shape[0], batch_size, False)],
        dim=0,
    )

    results = {}
    if metric > 0:
        evaluator.K = metric
        train_hits = evaluator.eval({"y_pred_pos": pos_train_pred, "y_pred_neg": neg_valid_pred})[f"hits@{metric}"]
        valid_hits = evaluator.eval({"y_pred_pos": pos_valid_pred, "y_pred_neg": neg_valid_pred})[f"hits@{metric}"]
        test_hits = evaluator.eval({"y_pred_pos": pos_test_pred, "y_pred_neg": neg_test_pred})[f"hits@{metric}"]
        results[f"Hits@{metric}"] = (train_hits, valid_hits, test_hits)
    else:
        train_mrr = evaluator.eval({"y_pred_pos": pos_train_pred, "y_pred_neg": neg_valid_pred.repeat(pos_train_pred.size(0), 1)})["mrr_list"].mean().item()
        valid_mrr = evaluator.eval({"y_pred_pos": pos_valid_pred, "y_pred_neg": neg_valid_pred.repeat(pos_valid_pred.size(0), 1)})["mrr_list"].mean().item()
        test_mrr = evaluator.eval({"y_pred_pos": pos_test_pred, "y_pred_neg": neg_test_pred.repeat(pos_test_pred.size(0), 1)})["mrr_list"].mean().item()
        results["MRR"] = (train_mrr, valid_mrr, test_mrr)

    return results, h.cpu()


def parseargs():
    parser = argparse.ArgumentParser()
    parser.add_argument("--use_valedges_as_input", action="store_true")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--dataset", type=str, default="collab")
    parser.add_argument("--batch_size", type=int, default=8192)
    parser.add_argument("--testbs", type=int, default=8192)
    parser.add_argument("--maskinput", action="store_true")
    parser.add_argument("--mplayers", type=int, default=1)
    parser.add_argument("--nnlayers", type=int, default=3)
    parser.add_argument("--hiddim", type=int, default=32)
    parser.add_argument("--ln", action="store_true")
    parser.add_argument("--lnnn", action="store_true")
    parser.add_argument("--res", action="store_true")
    parser.add_argument("--jk", action="store_true")
    parser.add_argument("--gnndp", type=float, default=0.3)
    parser.add_argument("--xdp", type=float, default=0.3)
    parser.add_argument("--tdp", type=float, default=0.3)
    parser.add_argument("--gnnedp", type=float, default=0.3)
    parser.add_argument("--predp", type=float, default=0.3)
    parser.add_argument("--preedp", type=float, default=0.3)
    parser.add_argument("--gnnlr", type=float, default=0.0003)
    parser.add_argument("--prelr", type=float, default=0.0003)
    parser.add_argument("--beta", type=float, default=1)
    parser.add_argument("--use_xlin", action="store_true")
    parser.add_argument("--tailact", action="store_true")
    parser.add_argument("--twolayerlin", action="store_true")
    parser.add_argument("--predictor", choices=predictor_dict.keys())
    parser.add_argument("--model", choices=convdict.keys())
    parser.add_argument("--save_gemb", action="store_true")
    parser.add_argument("--load", type=str)
    parser.add_argument("--loadmod", action="store_true")
    parser.add_argument("--savemod", action="store_true")
    parser.add_argument("--savex", action="store_true")
    parser.add_argument("--loadx", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--metric", type=int)
    parser.add_argument("--alpha_lr", type=float, default=0.001)
    return parser.parse_args()


def main():
    args = parseargs()
    print(args, flush=True)

    hpstr = (
        str(args)
        .replace(" ", "")
        .replace("Namespace(", "")
        .replace(")", "")
        .replace("True", "1")
        .replace("False", "0")
        .replace("=", "")
        .replace("epochs", "")
        .replace("runs", "")
        .replace("save_gemb", "")
    )

    writer = SummaryWriter(f"./rec/{args.model}_{args.predictor}")
    writer.add_text("hyperparams", hpstr)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    if args.dataset in ["Cora", "Citeseer", "Pubmed", "Photo", "CS", "Physics", "Computers", "Questions"]:
        evaluator = Evaluator(name="ogbl-ppa")
    else:
        evaluator = Evaluator(name=f"ogbl-{args.dataset}")

    predfn = predictor_dict[args.predictor]
    if args.predictor == "cn1":
        predfn = partial(predfn, use_xlin=args.use_xlin, tailact=args.tailact, twolayerlin=args.twolayerlin, beta=args.beta)

    ret = []
    run_best_record = []
    output_dir = f"result/{args.dataset}"
    os.makedirs(output_dir, exist_ok=True)

    for run in range(1, args.runs + 1):
        set_seed(run if args.seed == -1 else args.seed)
        best_score = []
        data, split_edge = loaddataset(args.dataset, args.use_valedges_as_input, args.load)
        data = data.to(device)

        pos_train_edge = split_edge["train"]["edge"].numpy()
        edge_weight = torch.ones(pos_train_edge.shape[0], dtype=torch.float).numpy()
        adj = ssp.csr_matrix((edge_weight, (pos_train_edge[:, 0], pos_train_edge[:, 1])), shape=(data.num_nodes, data.num_nodes))
        adj = adj + adj.T
        adj_2 = adj * adj
        adj_aug = SparseTensor.from_scipy(adj + args.gamma * adj_2).to(device)

        model = GCN(
            data.num_features,
            args.hiddim,
            args.hiddim,
            args.mplayers,
            args.gnndp,
            args.ln,
            args.res,
            data.max_x,
            args.model,
            args.jk,
            args.gnnedp,
            xdropout=args.xdp,
            taildropout=args.tdp,
            noinputlin=args.loadx,
        ).to(device)

        if args.loadx:
            with torch.no_grad():
                model.xemb[0].weight.copy_(torch.load(f"gemb/{args.dataset}_{args.model}_cn1_{args.hiddim}_{run}.pt", map_location="cpu"))
            model.xemb[0].weight.requires_grad_(False)

        predictor = predfn(args.hiddim, args.hiddim, 1, args.nnlayers, args.predp, args.preedp, args.lnnn).to(device)

        if args.loadmod:
            keys = model.load_state_dict(torch.load(f"gmodel/{args.dataset}_{args.model}_cn1_{args.hiddim}_{run}.pt", map_location="cpu"), strict=False)
            print("unmatched params", keys, flush=True)
            keys = predictor.load_state_dict(torch.load(f"gmodel/{args.dataset}_{args.model}_cn1_{args.hiddim}_{run}.pre.pt", map_location="cpu"), strict=False)
            print("unmatched params", keys, flush=True)

        alpha_params = [predictor.alpha]
        other_predictor_params = [param for name, param in predictor.named_parameters() if name != "alpha"]
        optimizer = torch.optim.Adam(
            [
                {"params": alpha_params, "lr": args.alpha_lr},
                {"params": other_predictor_params, "lr": args.prelr},
                {"params": model.parameters(), "lr": args.gnnlr},
            ]
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.gnnlr * 0.01)
        bestscore = None

        for epoch in range(1, args.epochs + 1):
            start_time = time.time()
            loss = train(model, predictor, data, split_edge, optimizer, args.batch_size, adj_aug, args.maskinput)
            print(f"trn time {time.time() - start_time:.2f} s", flush=True)
            results, h = test(model, predictor, data, split_edge, evaluator, args.testbs, adj_aug, args.use_valedges_as_input, args.metric)

            if bestscore is None:
                bestscore = {key: list(results[key]) for key in results}

            for key, result in results.items():
                writer.add_scalars(f"{key}_{run}", {"trn": result[0], "val": result[1], "tst": result[2]}, epoch)

            for key, result in results.items():
                train_hits, valid_hits, test_hits = result
                if valid_hits > bestscore[key][1]:
                    bestscore[key] = list(result)
                    if args.save_gemb:
                        torch.save(h, f"gemb/{args.dataset}_{args.model}_{args.predictor}_{args.hiddim}.pt")
                    if args.savex:
                        torch.save(model.xemb[0].weight.detach(), f"gemb/{args.dataset}_{args.model}_{args.predictor}_{args.hiddim}_{run}.pt")
                    if args.savemod:
                        torch.save(model.state_dict(), f"gmodel/{args.dataset}_{args.model}_{args.predictor}_{args.hiddim}_{run}.pt")
                        torch.save(predictor.state_dict(), f"gmodel/{args.dataset}_{args.model}_{args.predictor}_{args.hiddim}_{run}.pre.pt")

                best_score.append(bestscore[key][2])
                print(key)
                print(
                    f"Run: {run:02d}, "
                    f"Epoch: {epoch:02d}, "
                    f"Loss: {loss:.4f}, "
                    f"Train: {100 * train_hits:.2f}%, "
                    f"Valid: {100 * valid_hits:.2f}%, "
                    f"Test: {100 * test_hits:.2f}%"
                )

            scheduler.step()

        print(f"best {bestscore}")
        if args.dataset == "collab":
            ret.append(bestscore["Hits@50"][-2:])
        elif args.dataset == "ppa":
            ret.append(bestscore["Hits@100"][-2:])
        elif args.dataset == "ddi":
            ret.append(bestscore["Hits@20"][-2:])
        elif args.dataset == "citation2":
            ret.append(bestscore[-2:])
        elif args.dataset in ["Pubmed", "Cora", "Citeseer"]:
            ret.append(bestscore["Hits@100"][-2:])
        elif args.dataset in ["Photo", "CS", "Physics", "Computers"]:
            ret.append(bestscore["Hits@50"][-2:])
        else:
            raise NotImplementedError

        record_positions = list(range(50, args.epochs + 1, 50))
        best_record = [(pos, best_score[pos - 1]) for pos in record_positions if pos <= len(best_score)]
        run_best_record.append(best_record)

    print(ret)
    ret = np.array(ret)
    print(f"Final result: val {np.average(ret[:, 0]):.4f} {np.std(ret[:, 0]):.4f} tst {np.average(ret[:, 1]):.4f} {np.std(ret[:, 1]):.4f}")


if __name__ == "__main__":
    main()
