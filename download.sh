#!/bin/bash
# Raw data into data/: bash download.sh [-j N] [ml1m] [baby] [pet] [elec] [books]   (no dataset = all)
# -j N: N files at the same time (default 4). Files already present are skipped. Amazon sets are preprocessed on first load.
set -e
cd "$(dirname "$0")"
J=4
if [ "$1" = -j ]; then J=$2; shift 2; fi
SETS=${*:-ml1m baby pet elec books}
HF=https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e  # pinned commit (last change 2024-12-08)
declare -A CAT=([baby]=Baby_Products [pet]=Pet_Supplies [elec]=Electronics [books]=Books)

get() {  # url file [insecure]: download to file.part, then rename (aria2c with $J connections if installed, else curl)
    [ -s "$2" ] && { echo "have $2"; return 0; }
    mkdir -p "$(dirname "$2")"
    rm -f "$2.part" "$2.part.aria2"   # never resume or keep a partial file
    echo "get $2"
    if command -v aria2c > /dev/null; then
        aria2c -q -x "$J" -d "$(dirname "$2")" -o "$(basename "$2").part" "$1" || { echo "FAILED $1"; return 1; }
    elif ! curl -sSfL --retry 3 -o "$2.part" "$1"; then
        [ -n "$3" ] || { echo "FAILED $1"; return 1; }   # only ML-1M (md5-checked) may retry without certificate check
        echo "retrying $1 without certificate check (md5 is checked)"
        curl -ksSfL --retry 3 -o "$2.part" "$1" || { echo "FAILED $1"; return 1; }
    fi
    mv "$2.part" "$2"
}
export -f get
export J

LIST=()
for s in $SETS; do
    if [ "$s" = ml1m ]; then
        LIST+=("https://files.grouplens.org/datasets/movielens/ml-1m.zip" data/ml1m/ml-1m.zip insecure)
    elif [ -n "${CAT[$s]}" ]; then
        c=${CAT[$s]}
        LIST+=("$HF/benchmark/5core/rating_only/$c.csv" "data/$s/$c.csv" "" "$HF/raw/meta_categories/meta_$c.jsonl" "data/$s/meta_$c.jsonl" "")
    else
        echo "unknown dataset $s (ml1m baby pet elec books)"; exit 1
    fi
done
printf '%s\0' "${LIST[@]}" | xargs -0 -n 3 -P "$J" bash -c 'get "$0" "$1" "$2"' || { echo "some downloads failed; rerun to retry"; exit 1; }

if [[ " $SETS " == *" ml1m "* ]]; then
    echo "c4d9eecfca2ab87c1945afe126590906  data/ml1m/ml-1m.zip" | md5sum -c --quiet || { rm -f data/ml1m/ml-1m.zip; echo "ml-1m.zip: wrong md5, removed"; exit 1; }
    [ -s data/ml1m/ml-1m/ratings.dat ] || unzip -q -o data/ml1m/ml-1m.zip -d data/ml1m
fi
echo done
