# Sources and attribution

The [MIT license](../LICENSE) applies to the original code in this repository. Each external input retains its own terms. The repository includes download manifests and derived aggregate counts. It excludes checkpoints, dataset texts, tokenized requests and private working files.

| Input | Upstream source | Revision and verification | Upstream terms |
| --- | --- | --- | --- |
| CLINC150 | Larson et al., [An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction](https://github.com/clinc/oos-eval) | [Exact file hashes](../inputs/clinc.json) of data_full.json and domains.json. The upstream URL tracks a branch and the downloader rejects changed contents. | [CC BY 3.0](https://github.com/clinc/oos-eval/blob/master/LICENSE) |
| MASSIVE | FitzGerald et al., [Amazon Science dataset card](https://huggingface.co/datasets/AmazonScience/massive) | [Pinned Parquet revision and hashes](../inputs/massive.json) for English and Spanish | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| SmolLM2-135M-Instruct | [Hugging Face TB](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) | [File hashes](../inputs/smol.json) | Apache 2.0 |
| Qwen2.5-0.5B-Instruct | [Qwen](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) | [File hashes](../inputs/qwen.json) | Apache 2.0 |

The scripts deduplicate utterances, select subsets, construct simulated calls from intent labels, and in the profile study add synthetic profile IDs. The bilingual study aligns and deduplicates translations by source ID. Exact selection rules are in [protocols](../protocols/). The results are derived research measurements. No upstream author endorses these modifications.

## Related work

[Provable Repair of Deep Neural Networks](https://arxiv.org/abs/2104.04413) studies minimal neural network repair. [EMMET](https://aclanthology.org/2024.findings-emnlp.903/) studies equality-constrained knowledge editing. [On-Policy Replay](https://arxiv.org/abs/2605.29495) studies reuse of model generations for continual fine-tuning. Here we compare the costs of two specific preservation requirements and their observed transfer to short greedy outputs. These citations provide context. They do not establish novelty or an empirical win over those methods.
