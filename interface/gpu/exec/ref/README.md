Pinned copies of `interface/gpu/sim/{gpusim,model,gpu_model,compare}.py` as of commit 81e0591,
unmodified. The executor (`../`) is verified bit for bit against these. Regenerate with

    for f in gpusim model gpu_model compare; do git show 81e0591:interface/gpu/sim/$f.py > $f.py; done
