# Exploiting human players with a fixed reference bot

The recommended starting point is a small, pooled model of human decisions, a response constrained toward a frozen strong bot, and a separate check of the complete response's worst-case value. Keeping action probabilities close to the reference and preserving robustness are related but distinct objectives.

[Research review and proposed experiments](RESEARCH.md) explains the algorithms, their guarantees, and their fit to this repository. This is a literature and data review; no exploitative bot has been trained or deployed.

All work for this investigation is kept here. The earlier audit scripts and aggregate summary were moved from `artifacts/repo_orientation_20261126/` into [audit](audit/). The two earlier pytest artifact directories were moved into `test_artifacts/`. Website code and original backups were read only. Multiplayer work is outside this investigation.

The local 24 November 2026 backup contains 28,666 signed-in game rows across variants. The 69-claim variant has 10,097 rows, of which 8,833 pass the free-play, uncoached, valid-terminal filter. Those 8,833 hands belong to 20 account IDs, with 92.4% coming from the top ten. See [the aggregate audit](audit/human_data_summary.json). These are account counts, not verified distinct people, and the filter cannot rule out every form of assistance.

The Noam Brown remark is in [his Latent Space interview](https://latent.space/p/noam-brown/), in the discussion starting at 00:45:46. He explicitly suggests transferring techniques from Diplomacy to exploitative poker. That is a research suggestion, not a demonstrated few-hand poker result.

Suggested reading order: **01, 02, 03, 04**, then **12** as a recent preprint. Read **05 and 11** for repeated-play guarantees; **06 and 09** before attempting to integrate exploitation into depth-limited search.

| File | Paper and relevance |
| --- | --- |
| [01](papers/01_data_biased_robust_counter_strategies_2009.pdf) | Johanson and Bowling, **Data Biased Robust Counter Strategies**, AISTATS 2009. The closest classic match to exploiting sparse observations with uneven confidence. [Author page](https://johanson.ca/publications/poker/2009-aistats-dbr/2009-aistats-dbr.html). |
| [02](papers/02_kl_regularized_search_human_like_gameplay_2022.pdf) | Jacob et al., **Modeling Strong and Human-Like Gameplay with KL-Regularized Search**, ICML 2022. Brown coauthor; anchoring search toward a reference policy. [Proceedings](https://proceedings.mlr.press/v162/jacob22a.html). |
| [03](papers/03_computing_robust_counter_strategies_2007.pdf) | Johanson, Zinkevich and Bowling, **Computing Robust Counter-Strategies**, NIPS 2007, proceedings 2008. Restricted Nash response. [Author page](https://www.johanson.ca/publications/poker/2007-nips-rnash/2007-nips-rnash.html). |
| [04](papers/04_safe_robust_subgame_exploitation_2024.pdf) | Ge et al., **Safe and Robust Subgame Exploitation in Imperfect Information Games**, ICML 2024. OX-Search and safety relative to an approximate blueprint. [Proceedings](https://proceedings.mlr.press/v235/ge24b.html). |
| [05](papers/05_safe_exploitation_epsilon_equilibrium_2023.pdf) | Jeary and Turrini, **Safe Opponent Exploitation For Epsilon Equilibrium Strategies**, 2023 preprint. Prime-safe repeated-game exploitation. [arXiv](https://arxiv.org/abs/2307.12338). |
| [06](papers/06_continual_depth_limited_responses_2024.pdf) | Milec, Kubicek and Lisy, **Continual Depth-limited Responses for Computing Counter-strategies in Sequential Games**, 2024 version. CDBR/CDRNR and the difficulty of composing robust responses with search. [arXiv v7](https://arxiv.org/abs/2112.12594v7). |
| [07](papers/07_bayes_bluff_opponent_modelling_2005.pdf) | Southey et al., **Bayes' Bluff: Opponent Modelling in Poker**, UAI 2005. Bayesian opponent inference and response. [arXiv copy](https://arxiv.org/abs/1207.1411). |
| [08](papers/08_diplodocus_human_regularized_planning_2022.pdf) | Bakhtin et al., **Mastering the Game of No-Press Diplomacy via Human-Regularized Reinforcement Learning and Planning**, 2022. Brown coauthor; DiL-piKL and Diplodocus. [arXiv](https://arxiv.org/abs/2210.05492). |
| [09](papers/09_brown_sandholm_safe_nested_subgame_solving_2017.pdf) | Brown and Sandholm, **Safe and Nested Subgame Solving for Imperfect-Information Games**, 2017. Safe refinement foundations. [arXiv](https://arxiv.org/abs/1705.02955). |
| [10](papers/10_safe_opponent_exploitation_subgame_refinement_2022.pdf) | Liu et al., **Safe Opponent-Exploitation Subgame Refinement**, NeurIPS 2022. SES, useful to compare with the limitations discussed in 06 and 04. [Proceedings PDF](https://papers.nips.cc/paper_files/paper/2022/file/b12a1d1014e952e676f5d6931d03241a-Paper-Conference.pdf). |
| [11](papers/11_ganzfried_sandholm_safe_opponent_exploitation_2012.pdf) | Ganzfried and Sandholm, **Safe Opponent Exploitation**, EC 2012. The repeated-play expected-surplus approach. [Author PDF](https://www-2.cs.cmu.edu/~sandholm/safeExploitation.ec12.pdf). |
| [12](papers/12_confidence_scheduled_restricted_responses_2026_preprint.pdf) | Li and Huang, **Agents That Certify Their Own Exploits**, July 2026 preprint. CS-RNR: propose restricted responses, then certify the exact deployed policy. [arXiv](https://arxiv.org/abs/2607.28520). |

All PDFs came from public author, proceedings, or arXiv links. [The manifest](papers/manifest.json) records URLs and versions; [download receipts](papers/download_receipt.json) include SHA-256 hashes; [inspection receipts](papers/inspection_receipt.json) record readable page counts. PDFs are unchanged originals.

`download_papers.py` retrieves missing papers and validates PDF signatures. `inspect_papers.py` extracts text and renders previews using dependencies installed only in `_vendor/`. `_vendor/`, `_extracted/`, `_previews/`, and test artifacts are ignored by this folder's `.gitignore`. The main virtual environment was not updated by the PDF installation.
