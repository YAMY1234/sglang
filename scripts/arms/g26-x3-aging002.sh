# x3 + SPF aging 0.02（上限约 200 万 token，128 棵树时约 150 s）。和 g25 一起找「长尾有上限、吞吐不掉」的 aging 值。
source $S/arms/x3-spf-rssm.sh
FLAGS+=(--shortest-prefill-aging-factor 0.02)
