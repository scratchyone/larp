#!/bin/bash
# fpstats.sh <dxil-dir> > out.tsv : float-op mix per translated DXIL file (dxc -dumpbin)
d=$1
echo -e "file\tinsts\tfadd\tfmul\tfdiv\trcp\tfmad\tfcmp\tselect_f"
ls "$d" | grep -E '\.dxil$' | xargs -P4 -I{} sh -c '
t=$(dxc -dumpbin "'"$d"'/{}" 2>/dev/null | grep -E "^ +%[0-9]+ = |^ +call |^ +store ")
c() { printf "%s\n" "$t" | grep -c -E "$1"; }
printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" {} "$(printf "%s\n" "$t" | wc -l)" "$(c "= f(add|sub) ")" "$(c "= fmul ")" "$(c "= fdiv ")" "$(c "= fdiv (fast )?float 1\.0+e\+00")" "$(c "@dx\.op\.tertiary\.f(32|16)\(i32 46,")" "$(c "= fcmp ")" "$(c "= select i1 [^,]*, float ")"
'
