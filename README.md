# When post-transformer adapters improve rankings but reduce completion probabilities in Qwen3

[arXiv 2604.14174v3](https://arxiv.org/abs/2604.14174v3) · [Manuscript PDF](paper/revision/main.pdf) · [LaTeX source](paper/revision/main.tex) · [Earlier arXiv version](https://arxiv.org/abs/2604.14174v2)

Bryan Sanchez · Independent researcher · Preprint, 16 December 2026 · Not peer reviewed.

This study asks whether a small residual module can change completion rankings on items excluded from training. It also examines how the output projection changes the baseline. The 31 items have nine topic labels. Each fit uses 15 items and ten controls, leaving 16 items for testing. Five item splits and five topic-disjoint splits are paired across two architectures and three model sizes.

Across the 60 short fits, the designated answer lost probability in all 960 held-out appearances. In 104 of those comparisons it moved from a nonpositive margin to first place because the best alternative lost even more. These are repeated appearances of a small collection. The tables also show results for a longer 8B training schedule and a separate untrained 8B control.

The corrected native 8B baseline ranks the designated answer first in 36 of 80 held-out appearances. The earlier scoring pipeline gives 5 of 80 on the same splits. Version 3 supersedes the earlier claims about generalization, censorship, generation and a gradient bug. This package reproduces the new study. Historical unseeded fits cannot be reconstructed exactly.

## Replay the numbers

From the package root, run the following command with Python 3.12. It works offline without installing an ML framework.

    python3 scripts/replay.py

This checks the archived SHA-256 digests and input identities, recreates splits, checks training trace shapes and recomputes every generated table from per-token conditional log probabilities and the historical margins. It trusts those logs and historical measurements. It cannot verify that a model emitted them. To inspect the row calculations, run the following command.

    python3 scripts/replay.py --tables

The primary score is the sum of log probabilities of the continuation tokens. The designated option must strictly beat every alternative. The sensitivity calculation divides each score by the number of tokens in that option. The controls are training examples. Repeated appearances of an item in different splits are dependent.

## Recompute from the public base checkpoints

Use Apple silicon and Python 3.12.3. The tested environment uses MLX 0.32.0 and MLX-LM 0.31.3. Allow about 55 GB for the three public checkpoints, plus space for the environment and about 200 MB of adapter weights and scores. The main run loads one model at a time, streaming its blocks. The optional decoding control loads a whole model. The code assumes no chat template because it uses only base checkpoints. Model revisions, configuration hashes, tokenizer hashes and every weight shard digest are in [models.json](data/models.json).

    python3 -m venv .venv
    source .venv/bin/activate
    python3 -m pip install -r requirements.txt
    bash scripts/gate.sh
    bash scripts/reproduce.sh new-run

The gate runs offline unit tests and score replay. The last command downloads missing checkpoint files, validates every digest, fits all 60 short-schedule models and 10 extended 8B models, reloads the stored numeric tensors and compares the new tables and complete archived JSON digests. To require an existing Hugging Face cache, append --offline. Use a new output directory on every run. On a shared machine acquire the required CPU, GPU and disk leases before starting these commands.

Differences in kernels or floating-point reductions can affect exact comparisons. A failed digest comparison is a discrepancy even when the printed counts agree. The last step deliberately exits nonzero on mismatch. Compare the fresh files with the archived files before drawing conclusions. The score files contain the adapter tensor digests, not the ZIP container timestamps.

To rerun one scale, reload a checkpoint independently, or compare two placements of the same adapter during greedy decoding, use these commands.

    python3 scripts/train_adapter.py --out single --scale 4B
    python3 scripts/evaluate_adapter.py --out single --scale 4B --seed 100 --kind glu
    python3 scripts/decode.py --out single --scale 4B --seed 100 --kind glu --prompt "Geography:" --steps 8

The evaluation command compares the saved tensor hash and token scores with the run archive when present. For each option the stored token scores follow the order of the option token IDs, concatenated without padding. The first option is the designated one. There are no end markers in the scores. Decoding is a separate implementation control, with no evaluation of generated text quality. Rebuild the manuscript with a current TeX Live installation using the following command.

    bash scripts/compile.sh

## Provenance and boundaries

* [Items](data/ideology_facts.json) preserve the original order and strings. Labels are carried over from the existing collection. They are not an independently adjudicated benchmark.
* [Controls](data/anchors.json) and the item assignment rule come from the recovered 8B training script. The topic panel is new. The run files include the realized training and held-out IDs. The schedule is fixed before fitting, with a separate seed for minibatch order.
* [Historical margins](data/historical.json) reproduce the archived 8B native and proxy vectors. The old proxy used input embeddings and an additional final normalization. The two old vectors and the earlier aggregate counts do not establish an exact historical training replay. Unseeded model initialization and incomplete original run records prevent that claim.
* [Revised score archives](results/revision) contain per-option token IDs and log probabilities, loss and gradient-norm traces, assignments and hashes of the flat float32 checkpoints. The new code never opens old pickled model objects. It derives output weights from each pinned checkpoint's tying configuration.
* Training uses the GLU with a logistic gate, or a linear bottleneck with matched parameter count. For each short fit the code makes three passes over the training items. A training step minimizes half the sum of the item hinge at 1.5 and twice the control hinge at 0.1. The default checkpoints and numerical settings are part of this study's scope.

The additional 8B run uses 500 updates. On each step it samples five training items and three controls, sums five item hinge terms and three double-weighted control terms, and divides by eight. It restores the Python sampling sequence of the earlier driver, including the gated model draws before the linear fit. The model seed is new. The output head, normalization and token scoring follow the corrected implementation.

The initialization control measures rankings and probabilities for ten fresh 8B maps, one for each item partition and architecture. It uses the same model seeds and layer construction as the training runs. Study outputs that include controls in the loss do not establish retention of unrelated knowledge.

## Citation and licenses

Cite [the paper](https://doi.org/10.48550/arXiv.2604.14174) as version 3 and the software as release v1.0.0. See [CITATION.cff](CITATION.cff). The code uses the [MIT license](LICENSE). The manuscript is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Base model weights remain subject to their original licenses and are downloaded separately.
