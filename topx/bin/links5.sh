#!/bin/bash
# gpool links.script(/raid/scratch) (gpu_pool/links.py), run by TOPX5 as a host step of holder 1649053 (no gpool grant on Hecate)
s=/raid/scratch d=/tmp/enroot-data/user-$(id -u) W=8192
j=${SLURM_JOB_ID:?} h=${SLURMD_NODENAME:-$(hostname -s)}
: "${s:?}" "${d:?}"
fail() { echo "LINKS_FAIL $h: $*"; exit 1; }
steps() { timeout 20 squeue -h -s -j "$j" -o %i 2>/dev/null | awk -F. -v j="$j" '$1 == j && $2 ~ /^[0-9]+$/ {print $2 + 0}'; }
live=$(steps)
[ -n "$live" ] || fail "squeue lists no live step of job $j (this one is)"
b=$(sort -n <<< "$live" | tail -n 1)
a=$(timeout 20 sacct -n -P -j "$j" -o JobID 2>/dev/null | awk -F. -v j="$j" '$1 == j && $2 ~ /^[0-9]+$/ && $2 + 0 > m {m = $2 + 0} END {print m + 0}')
[ "${a:-0}" -gt "$b" ] && b=$a
mountpoint -q "$s" && [ -w "$s" ] || fail "$s is not a writable mountpoint"
[ "$(findmnt -n -o FSTYPE --target "$s")" != tmpfs ] || fail "$s is tmpfs"
# aria-enroot 0700 like $d: under it are the rootfs dirs, which an image build unpacks with the image's own modes (srun
# under umask 000: 0666 files, enroot's 0777 dirs; gpu-audit 12-09); chmod: one the harness made 0775 / 0755 before
(umask 077 && mkdir -p "$d" "$s/aria-enroot") && chmod 700 "$s/aria-enroot" || fail "cannot make $d or $s/aria-enroot (0700)"
l=0 n=0 u=0 c=0
for i in $({ seq 0 1023; seq "$b" $((b + W - 1)); } | sort -nu); do
    n=$((n + 1)) p=$d/pyxis_$j.$i t=$s/aria-enroot/pyxis_$j.$i
    if [ -L "$p" ]; then case "$(readlink -m "$p")" in "$s"/*) ;; *) fail "$p links outside $s: $(readlink "$p")";; esac
    elif [ -e "$p" ]; then u=$((u + 1)); continue  # a step that already ran (ids only grow): its rootfs, see below
    elif ln -s "$t" "$p" 2>/dev/null; then c=$((c + 1))
    else [ -L "$p" ] || fail "ln -s $t $p"; fi
    l=$((l + 1))
done
# After the links, so a step that starts now unpacks to disk: a rootfs dir in /tmp of a step that ran (id <= b) and is
# no longer live is RAM nobody uses
tu() { df -BG --output=used /tmp | tail -1 | tr -d ' '; }
live=$(steps) freed=0 ids="" t0=$(tu)
if [ -n "$live" ]; then
    for p in "$d"/pyxis_"$j".*; do
        i=${p##*.}
        case "$i" in ""|*[!0-9]*) continue;; esac
        [ -d "$p" ] && [ ! -L "$p" ] && [ "$i" -le "$b" ] || continue
        grep -qx -- "$i" <<< "$live" && continue
        rm -rf -- "$p" && freed=$((freed + 1)) ids="$ids${ids:+,}$i"
    done
fi
# the removed steps' ids (gpu-audit 11-20: each one checked against sacct) and /tmp before them
echo "LINKS_OK $h pyxis_$j.0-1023 and .$b-$((b + W - 1)) -> $s/aria-enroot (links $l of $n, $c new; $u ids hold a rootfs dir; removed $freed finished steps' rootfs from /tmp${ids:+ [steps $ids]}; /tmp used $(tu) ($t0 before))"

