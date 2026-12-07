#!/usr/bin/env bash
set -e

# ==============================================================================
# Configurazione predefinita (sovrascrivibile da riga di comando)
# Esempio: bash benchmark.sh ref v1_rc v1_2_rc v2_uvm_rc v3_uvm_rc
# ==============================================================================
DEFAULT_VERSIONS=("ref" "v1_rc" "v1_2_rc" "v2_uvm_rc" "v3_uvm_rc")
DATASETS=("mini" "small" "standard" "large" "extralarge")
RUNS=3  # Numero di esecuzioni per calcolare la media dei tempi
OUT_CSV="$(pwd)/benchmark_results.csv"

if [ "$#" -gt 0 ]; then
    VERSIONS=("$@")
else
    VERSIONS=("${DEFAULT_VERSIONS[@]}")
fi

# Compila al volo un verificatore numerico in C++ che restituisce:
# <max_abs_err> <max_rel_err> <mismatches>
VERIFIER_BIN=$(mktemp /tmp/adi_verify_XXXXXX)
VERIFIER_SRC="${VERIFIER_BIN}.cpp"

cat << 'CPPEOF' > "$VERIFIER_SRC"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    std::ifstream f1(argv[1]), f2(argv[2]);
    if (!f1 || !f2) return 2;

    std::string s1, s2;
    size_t mismatches = 0;
    size_t finite_compared = 0;
    size_t inf_nan_matches = 0;
    double max_abs_err = 0.0;
    double max_rel_err = 0.0;

    while (true) {
        bool ok1 = static_cast<bool>(f1 >> s1);
        bool ok2 = static_cast<bool>(f2 >> s2);
        if (ok1 != ok2) {
            std::printf("SIZE_MISMATCH SIZE_MISMATCH 1\n");
            return 1;
        }
        if (!ok1) break;

        char* end1 = nullptr;
        char* end2 = nullptr;
        double r = std::strtod(s1.c_str(), &end1);
        double v = std::strtod(s2.c_str(), &end2);

        if (*end1 != '\0' || *end2 != '\0') {
            if (s1 != s2) mismatches++;
            continue;
        }

        if (std::isnan(r) && std::isnan(v)) {
            inf_nan_matches++;
            continue;
        }
        if (std::isinf(r) && std::isinf(v) && (std::signbit(r) == std::signbit(v))) {
            inf_nan_matches++;
            continue;
        }
        if ((std::isinf(r) || std::abs(r) > 1e290) && (std::isinf(v) || std::abs(v) > 1e290)) {
            inf_nan_matches++;
            continue;
        }

        if (std::isnan(r) || std::isnan(v) || std::isinf(r) || std::isinf(v)) {
            mismatches++;
            continue;
        }

        finite_compared++;
        double abs_err = std::abs(r - v);
        double denom = std::max(std::abs(r), std::abs(v));
        double rel_err = (denom > 0.0) ? (abs_err / denom) : 0.0;

        if (abs_err > max_abs_err) max_abs_err = abs_err;
        if (rel_err > max_rel_err) max_rel_err = rel_err;

        // Tolleranza relativa 1e-5 + tolleranza assoluta 1e-2 (copre arrotondamento %0.2lf e 1 ULP)
        double tol = std::max(1e-5 * denom, 1e-2);
        if (abs_err > tol) mismatches++;
    }

    if (finite_compared == 0 && inf_nan_matches > 0) {
        std::printf("Inf/NaN Inf/NaN %zu\n", mismatches);
    } else {
        std::printf("%.2e %.2e %zu\n", max_abs_err, max_rel_err, mismatches);
    }

    return (mismatches == 0) ? 0 : 1;
}
CPPEOF

g++ -O2 "$VERIFIER_SRC" -o "$VERIFIER_BIN"
trap 'rm -f "$VERIFIER_BIN" "$VERIFIER_SRC"' EXIT

echo "=============================================================================================================="
echo " Avvio Benchmark & Validazione ADI"
echo " Versioni : ${VERSIONS[*]}"
echo " Dataset  : ${DATASETS[*]}"
echo " Ripetizioni per media tempi: $RUNS"
echo " Output   : $OUT_CSV"
echo "=============================================================================================================="

echo "dataset,version,status,max_abs_err,max_rel_err,mismatches,avg_time_sec,min_time_sec,speedup_vs_ref" > "$OUT_CSV"

declare -A REF_TIMES

for ds in "${DATASETS[@]}"; do
    echo ""
    echo ">>> DATASET: ${ds^^}"
    ref_dump="/tmp/hpc-lab-cuda-ref_${ds}.txt"

    # 1. Genera dump di riferimento se non esiste
    if [ ! -e "$ref_dump" ]; then
        echo "  [REF] Generazione output di riferimento per $ds..."
        make clean VER=ref > /dev/null
        make build VER=ref DATASET="$ds" DUMP_ARRAYS=1 > /dev/null
        ./adi_ref 2> "$ref_dump" > /dev/null
    fi

    for ver in "${VERSIONS[@]}"; do
        if [ ! -f "adi_${ver}.cu" ]; then
            echo "  [$ver] File adi_${ver}.cu non trovato, salto."
            continue
        fi

        # --- FASE A: VALIDAZIONE CORRETTEZZA & CALCOLO ERRORE ---
        if [ "$ver" = "ref" ]; then
            status="REF"
            max_abs_err="0.00e+00"
            max_rel_err="0.00e+00"
            mismatches="0"
        else
            make clean VER="$ver" > /dev/null
            make build VER="$ver" DATASET="$ds" DUMP_ARRAYS=1 > /dev/null
            ver_dump=$(mktemp)
            ./adi_"$ver" 2> "$ver_dump" > /dev/null

            if verify_out=$("$VERIFIER_BIN" "$ref_dump" "$ver_dump"); then
                status="PASS"
            else
                status="FAIL"
            fi
            max_abs_err=$(echo "$verify_out" | awk '{print $1}')
            max_rel_err=$(echo "$verify_out" | awk '{print $2}')
            mismatches=$(echo "$verify_out" | awk '{print $3}')
            rm -f "$ver_dump"
        fi

        # --- FASE B: MISURAZIONE TEMPI (senza DUMP_ARRAYS) ---
        make clean VER="$ver" > /dev/null
        make build VER="$ver" DATASET="$ds" > /dev/null

        times=()
        for ((r=1; r<=RUNS; r++)); do
            t=$(./adi_"$ver" | tr -d '[:space:]')
            times+=("$t")
        done

        stats=$(printf "%s\n" "${times[@]}" | awk '
            BEGIN { min = 999999999; sum = 0 }
            {
                if ($1 < min) min = $1;
                sum += $1;
            }
            END { printf "%.6f %.6f", sum/NR, min }
        ')
        avg_t=$(echo "$stats" | awk '{print $1}')
        min_t=$(echo "$stats" | awk '{print $2}')

        if [ "$ver" = "ref" ]; then
            REF_TIMES["$ds"]="$avg_t"
            speedup="1.00x"
        elif [ -n "${REF_TIMES[$ds]}" ]; then
            speedup=$(awk -v ref="${REF_TIMES[$ds]}" -v cur="$avg_t" 'BEGIN { printf "%.2fx", ref / cur }')
        else
            speedup="N/A"
        fi

        printf "  %-11s | %-4s | AbsErr: %-9s | RelErr: %-9s | ErrCnt: %-6s | Media: %9s s | Min: %9s s | Speedup: %s\n" \
               "$ver" "$status" "$max_abs_err" "$max_rel_err" "$mismatches" "$avg_t" "$min_t" "$speedup"

        echo "$ds,$ver,$status,$max_abs_err,$max_rel_err,$mismatches,$avg_t,$min_t,$speedup" >> "$OUT_CSV"
    done
done

make clean > /dev/null
echo ""
echo "=============================================================================================================="
echo " Completato! File CSV generato in:"
echo " $OUT_CSV"
echo "=============================================================================================================="
