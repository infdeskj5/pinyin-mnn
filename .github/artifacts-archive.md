Files that GitHub Actions runs in this repository kept as workflow artifacts, moved here to free the artifact storage quota. Each zip is the artifact exactly as GitHub served it. The name says which artifact and which run made it: `<artifact>-run<run id>.zip`. The run is at `https://github.com/infdeskj5/pinyin-mnn/actions/runs/<run id>`. The table at the end gives each run's workflow, commit, date and size, and `SHA256SUMS.txt` holds the checksums.

These are test results and a training checkpoint, not models for apps. The models are in the other releases.

## g2pW retraining (branch `retrain-g2pw`)

- **`checkpoint-run49676570778.zip`** (about 1.7 GB). Workflow "Retrain g2pW on CPP and release it", `train-g2pw.yml`. This is the PyTorch checkpoint from the last training round, the one the `g2pw-model-v3` release was converted from.
  - `best.pt` holds the weights of the epoch that scored best on the CPP dev split, which are the weights inside `g2pw-model-v3`.
  - `state.pt` is the resume state: model, optimizer, step counter and per-epoch history. A new round can carry on training from it.
  - Keep this only to train further or to convert again (ONNX, MNN). The app does not use it.

## Polyphone model tests

- **`g2p-eval-run48454075413.zip`** and **`g2p-eval-run48459580912.zip`**. Workflow "Evaluate polyphone disambiguation (g2pW vs BertPoly)", `eval-g2p.yml`. These are `report.md` files scoring the original g2pW MNN pack (v2) against BertPoly and pypinyin on the CPP test set. The second run is the corrected one: it treats `ü`/`v`/`u:` spellings as the same and lists g2pW's most frequent errors. This is where the 88% figure for the old Taiwan-trained pack came from.
- **`public-g2p-eval-run49718598305.zip`** and **`public-g2p-eval-run49733404741.zip`**. Workflow "Evaluate public polyphone models", `eval-public-g2p.yml`. These are `report.md` files scoring public models against their published CPP numbers.
  - The first run covers g2pM and G2PWModel_zh-Hans. zh-Hans is reported as not scorable because its published table does not match the model.
  - The second run adds g2pS (1M and Pro) and the retrained g2pW v3, and a separate check on AISHELL-3 transcripts. Results: g2pM 97.31%, g2pS-1M 98.23%, g2pW v3 99.05% on CPP.
- **`everyday-eval-run49738606617.zip`**. Workflow "Evaluate pinyin-pro and g2pW on everyday sentences", `eval-everyday.yml`.
  - `everyday.md` is the report: pinyin-pro, g2pW v3 and their combinations on the AISHELL-3 test transcripts, about 20,000 everyday sentences.
  - `everyday.json` has each scored character with its context, the reference reading and every system's reading. It is the base of the hand-checked benchmark.

## g2pW v3 against own-g2p-v5 on the same gold (branch `retrain-g2pw`)

- **`g2pw-own-gold-test_everyday-run51527448541.zip`**, **`g2pw-own-gold-test_cpp-run51527448541.zip`** and **`g2pw-own-gold-test_cvte-run51527448541.zip`**. Workflow "Score g2pW v3 on own-g2p's gold", `eval-own-gold.yml`. g2pW v3 (MNN fp16, one call per polyphone, as in the app) ran on the test files of infdeskj5/own-g2p-model at `e2aa392`: AISHELL-3 test, CPP test and CVTE-Poly held out, with own-g2p's hand corrections. The same run scored own-g2p-v5 on the same files; its scores are only in the run's job summary.
  - `<test>.md` is the report. It splits the labels into CPP polyphones (g2pW's model), fixed reading (characters CPP lists with one reading) and no answer, and lists the most frequent errors.
  - `<test>.json` has every label as `[text, index, char, gold, g2pW reading]`.
  - CPP polyphones, exact, g2pW v3 against own-g2p-v5 fp32 / int8: everyday 97.56% against 99.18% / 99.15%, CPP test 98.29% against 98.72% / 98.55%, CVTE 90.59% against 99.09% / 99.06%. own-g2p was trained on AISHELL-3 and CVTE-Poly, g2pW only on CPP.

## own-g2p-v5 with context rules and with pinyin-pro (branch `retrain-g2pw`)

- **`rules-eval-run51693866502.zip`**. Workflow "own-g2p-v5 with rules and with pinyin-pro", `eval-rules.yml`, on the test files of infdeskj5/own-g2p-model at `e2aa392`. The everyday test is split in two by a hash of the text: the 46 new rules in `scripts/python/pinyin_rules.py` were written from dev and half A only, half B is unseen.
  - `report.md` scores v5 alone, v5 with popup-ocr's rules and the new ones, pinyin-pro (built-in and "modern" dictionary), popup-ocr's way of combining a model with pinyin-pro (with g2pW v3 and with v5), and v5 falling back to pinyin-pro when unsure. It also gives each rule's fired / fixed / broke counts per set and where v5 and pinyin-pro disagree.
  - `errors_author.tsv` lists v5's errors on dev and half A, `rule_errors_author.tsv` the rules' wrong answers there, `scores.json` every score.
  - Everyday errors per 1,000 characters on half B: v5 1.30, with all rules 1.26, popup-ocr's combination with v5 7.56 (with g2pW v3, as the app did: 8.01). The rules fixed most of half A's errors but almost none on unseen text, and cost 0.07 points on CVTE. The run before it (51692364980, the same without the new rules) was deleted: every system in it is in this one.

## Word splitting and small models (branch `retrain-g2pw`)

Both artifacts below come from run 50204147459, workflow "Word splitting (LTP vs pinyin-pro) and g2pM/g2pS on everyday sentences", `eval-segmentation.yml`.

- **`segmentation-run50204147459.zip`**.
  - `segmentation.md` gives word-splitting F1 for LTP/small (the app's splitter) against pinyin-pro's `segment()`, with and without the @pinyin-pro/data "modern" dictionary. The test sets are SIGHAN 2005 PKU and MSR and UD Chinese GSDSimp. LTP scored 95.2 / 88.2 / 80.0, pinyin-pro with the modern dictionary 76.6 / 76.8 / 69.0.
  - `ltp_everyday.json` holds LTP's words and part-of-speech tags for the everyday sentences.
  - `ltp_gold_sets.json` holds LTP's output on the three gold sets.
- **`small-models-run50204147459.zip`**. `g2p_everyday.json` has the readings of g2pM, g2pS-1M and g2pS-Pro for the everyday sentences, with the models' sizes. These were used to check whether a small model could stand in for g2pW. On everyday text they scored 92–93% against 98.4% for g2pW v3. In the app's pipeline, g2pS made results worse and g2pM added only 0.15 points.

## zh-en translation tests (branch `main`)

- **`zh-en-eval-run48439838578.zip`**, **`zh-en-eval-run48443112151.zip`** and **`zh-en-eval-run48445584665.zip`**. Workflow "Evaluate zh-en translation engines", `eval-zh-en-translation.yml`.
  - Bergamot (slimt), quickmt (int8 ONNX) and VoxNexus-MT-0.6B (Q4_0 GGUF) translated the same WMT20 and WMT22 zh-en sentences, scored with COMET, BLEU and chrF.
  - Each zip has `report.md` and the systems' translations as `.txt` files.
  - In the first two runs Bergamot failed to build, so they score only quickmt and VoxNexus. The fixes were for CMake 4 and then GCC 13. The last run, 48445584665, is the only one that includes Bergamot.

## slimt fork vs updated PlayTranslate branch (branch `retrain-g2pw`)

- **`slimt-branches-run50974072776.zip`**. Workflow "Compare slimt branches (fork vs upstream) on zh-en Bergamot", `eval-slimt-branches.yml`. popup-ocr's Bergamot zh-en model ran on the WMT20, WMT21 and WMT22 zh-en test sets (5,823 sentences) with two slimt builds. One was infdeskj5/slimt `f634460`, now kept as branch `playtranslate-android-old`. The other was dominostars/slimt `a0a486c`, whose decoder adds each step's own target position.
  - `report.md` gives COMET, BLEU and chrF per set, a sentence-by-sentence comparison, a breakdown by source length, and examples. The updated branch scored COMET 78.64 against 75.01 and BLEU 29.50 against 25.21, and repeated phrases in 538 outputs against 1,754. This result is why popup-ocr moved to `a0a486c`.
  - `segments.json` holds every sentence with both translations and both COMET scores.
  - `src_*`, `ref_*` and `hyp_*` are the source, reference and translation text files, and `time_*` the translation times.
