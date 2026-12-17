Y=/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis; cd $Y; S=$Y/graph1/src/fc8e259a
A=""; for f in $(cd $S && find python -type f | sort); do A="$A $S/$f:$f"; done
python3 topx/bin/mkovl.py graph1 $Y/topx/ovl/m15fa-8150a350 $A | cut -c1-200
cat $Y/topx/ovl/graph1-*/SHA1SUMS
