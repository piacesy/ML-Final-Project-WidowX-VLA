# Only the sources, bibliography and prepared figures are needed.
set -eu
export TZ=UTC
cd "$(dirname "$0")"
for exe in xelatex bibtex; do
    test -n "$(command -v "$exe")" || { echo "Missing $exe" >&2; exit 1; }
done
job=$(mktemp -d)
export BIBINPUTS="$PWD:${BIBINPUTS:-}" BSTINPUTS="$PWD:${BSTINPUTS:-}"
export max_print_line=1200
failed() {
    tail -n 30 "$job/$1" >&2
    echo "Build logs: $job" >&2
    exit 1
}
latex_pass() {
    xelatex -no-shell-escape -halt-on-error -file-line-error -interaction=nonstopmode \
        -output-directory="$job" main.tex > "$job/xelatex.out" 2>&1 || failed xelatex.out
}
latex_pass
(cd "$job" && bibtex main > bibtex.out 2>&1) || failed bibtex.out
latex_pass
latex_pass
if grep -Eq 'Label\(s\) may have changed|Rerun to get cross-references right' "$job/main.log"; then
    latex_pass
fi
if grep -E 'Missing character|There were undefined|[Cc]itation .*undefined|Reference .*undefined|multiply defined|Label\(s\) may have changed' "$job/main.log"; then
    failed main.log
fi
if test -n "$(command -v pdfinfo)"; then
    count=$(LC_ALL=C pdfinfo "$job/main.pdf" | awk '/^Pages:/{print $2}')
    echo "Pages = $count"
    if [ "$count" -gt 10 ]; then
        echo "The course limit is 10 pages including citations. Check $job/main.pdf" >&2
        exit 1
    fi
fi
install -m 644 "$job/main.pdf" "report.pdf"
echo "Built $PWD/report.pdf"
if [ "${KEEP_LOGS:-0}" = 1 ]; then
    echo "Logs: $job"
else
    rm -r -- "$job"
fi
