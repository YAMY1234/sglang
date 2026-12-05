# x7 + HiCache 主机层 ratio 6（234 GB / 卡，内存够时的上限配置）。FLAGS 里先有 x6 的 --hicache-ratio 5，后加的 6 生效（argparse 取最后一个）；起服后看日志确认。
source $S/arms/o23-x6-pdt1k.sh
FLAGS+=(--hicache-ratio 6)
