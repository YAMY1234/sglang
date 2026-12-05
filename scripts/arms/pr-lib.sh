# 子 agent C 的定位变体用：drop_flag <flag> [跟的值个数=1]，从 FLAGS 里去掉这个开关和它的值。
drop_flag() { local n=$1 k=${2:-1} out=() i=0; while [ $i -lt ${#FLAGS[@]} ]; do if [ "${FLAGS[$i]}" = "$n" ]; then i=$((i+1+k)); continue; fi; out+=("${FLAGS[$i]}"); i=$((i+1)); done; FLAGS=("${out[@]}"); }
