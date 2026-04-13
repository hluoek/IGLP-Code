### Cora

`python NeighborOverlap.py  --runs 10 --dataset Cora --batch_size 616 --testbs 8192 --maskinput --mplayers 1 --nnlayers 3 --hiddim 256 --ln --lnnn --jk --gnndp 0.05 --xdp 0.7 --tdp 0.3 --gnnedp 0.0 --predp 0.05 --preedp 0.0 --gnnlr 0.002 --prelr 0.001 --beta 1 --use_xlin --tailact --predictor cn1 --model puregcn --seed -1 --gpu 0 --gamma 0.1 --metric 100`


### Citeseer

`python NeighborOverlap.py  --runs 10 --dataset Citeseer --batch_size 1060 --testbs 4096 --maskinput --mplayers 1 --nnlayers 3 --hiddim 256 --ln --lnnn --jk --gnndp 0.75 --xdp 0.4 --tdp 0.0 --gnnedp 0.0 --predp 0.55 --preedp 0.0 --gnnlr 0.008 --prelr 0.004 --beta 1 --use_xlin --tailact --twolayerlin --predictor cn1 --model puregcn --seed -1 --gpu 1 --gamma 0.1 --metric 100`


### Pubmed

`python NeighborOverlap.py  --runs 10 --dataset Pubmed --batch_size 4096 --testbs 8192 --maskinput --mplayers 1 --nnlayers 3 --hiddim 256 --ln --lnnn --jk --gnndp 0.1 --xdp 0.3 --tdp 0.0 --gnnedp 0.0 --predp 0.05 --preedp 0.0 --gnnlr 0.005 --prelr 0.001 --beta 1 --use_xlin --tailact --predictor cn1 --model puregcn --seed -1 --gpu 0 --gamma 0.1 --metric 100`


### CS

`python NeighborOverlap.py  --runs 10 --dataset CS --batch_size 4096 --testbs 8192 --maskinput --mplayers 1 --nnlayers 3 --hiddim 256 --ln --lnnn --jk --gnndp 0.2 --xdp 0.3 --tdp 0.0 --gnnedp 0.0 --predp 0.1 --preedp 0.4 --gnnlr 0.001 --prelr 0.002 --beta 1 --use_xlin --tailact --predictor cn1 --model puregcn --seed -1 --gpu 0 --gamma 0.0 --metric 50`


### Photo

`python NeighborOverlap.py  --runs 10 --dataset Photo --batch_size 2048 --testbs 1024 --maskinput --mplayers 1 --nnlayers 3 --hiddim 256 --ln --lnnn --jk --gnndp 0.1 --xdp 0.3 --tdp 0.0 --gnnedp 0.0 --predp 0.05 --preedp 0.4 --gnnlr 0.02 --prelr 0.01 --beta 1 --use_xlin --tailact --predictor cn1 --model puregcn --seed -1 --gpu 0 --gamma 0.0 --metric 50`


### Computers

`python NeighborOverlap.py  --runs 10 --dataset Computers --batch_size 2048 --testbs 1024 --maskinput --mplayers 1 --nnlayers 3 --hiddim 256 --ln --lnnn --jk --gnndp 0.1 --xdp 0.3 --tdp 0.0 --gnnedp 0.0 --predp 0.05 --preedp 0.6 --gnnlr 0.001 --prelr 0.002 --beta 1 --use_xlin --tailact --predictor cn1 --model puregcn --seed -1 --gpu 1 --gamma 0.0 --metric 50`


### Physics

`python NeighborOverlap.py  --runs 10 --dataset Physics --batch_size 2048 --testbs 8192 --maskinput --mplayers 1 --nnlayers 3 --hiddim 256 --ln --lnnn --jk --gnndp 0.1 --xdp 0.3 --tdp 0.0 --gnnedp 0.0 --predp 0.05 --preedp 0.0 --gnnlr 0.001 --prelr 0.002 --beta 1 --use_xlin --tailact --predictor cn1 --model puregcn --seed -1 --gpu 1 --gamma 0.0 --metric 50`

